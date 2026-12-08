// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use arrow_array::{
    ArrayRef, Int64Array, RecordBatch, StringArray, TimestampMillisecondArray, TimestampSecondArray,
};
use diskgraph_core::sortkey::SortKeyDecoder;
use diskgraph_index::edge_versions::EdgeVersionDirection;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::pkmap::Key;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::snapshot_mirror::verify_snapshot_integrity;
use diskgraph_ingest::versions::{
    build_versions, build_versions_with_options, reasons, HistorySpec, VersionsGateError,
    VersionsOptions, VersionsReport, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tempfile::TempDir;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);
type StrChange<'a> = (&'a str, &'a str, Option<&'a str>, Option<&'a str>, i64);

struct Fixture {
    dir: TempDir,
    index: PathBuf,
}

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn i64s(values: &[Option<i64>]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn strs(values: &[Option<&str>]) -> ArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

fn ts_secs(values: &[i64]) -> ArrayRef {
    Arc::new(TimestampSecondArray::from(values.to_vec()))
}

fn audit_columns_i64(changes: &[Change]) -> Vec<(&'static str, ArrayRef)> {
    let keys: Vec<i64> = changes.iter().map(|c| c.0).collect();
    let cols: Vec<&str> = changes.iter().map(|c| c.1).collect();
    let old: Vec<Option<&str>> = changes.iter().map(|c| c.2).collect();
    let new: Vec<Option<&str>> = changes.iter().map(|c| c.3).collect();
    let times: Vec<i64> = changes.iter().map(|c| c.4).collect();
    vec![
        ("key", Arc::new(Int64Array::from(keys))),
        ("column", Arc::new(StringArray::from(cols))),
        ("old_value", Arc::new(StringArray::from(old))),
        ("new_value", Arc::new(StringArray::from(new))),
        ("changed_at", Arc::new(TimestampMillisecondArray::from(times))),
    ]
}

fn audit_columns_str(changes: &[StrChange]) -> Vec<(&'static str, ArrayRef)> {
    let keys: Vec<&str> = changes.iter().map(|c| c.0).collect();
    let cols: Vec<&str> = changes.iter().map(|c| c.1).collect();
    let old: Vec<Option<&str>> = changes.iter().map(|c| c.2).collect();
    let new: Vec<Option<&str>> = changes.iter().map(|c| c.3).collect();
    let times: Vec<i64> = changes.iter().map(|c| c.4).collect();
    vec![
        ("key", Arc::new(StringArray::from(keys))),
        ("column", Arc::new(StringArray::from(cols))),
        ("old_value", Arc::new(StringArray::from(old))),
        ("new_value", Arc::new(StringArray::from(new))),
        ("changed_at", Arc::new(TimestampMillisecondArray::from(times))),
    ]
}

fn audit_log_json(path: &Path) -> Value {
    json!({
        "paths": [path],
        "key": "key",
        "changed_at": "changed_at",
        "column": "column",
        "old_value": "old_value",
        "new_value": "new_value",
    })
}

impl Fixture {
    fn new(tables: Vec<(Value, Vec<(&str, ArrayRef)>)>) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let mut specs = Vec::new();
        for (i, (mut table, columns)) in tables.into_iter().enumerate() {
            let source = dir.path().join(format!("table{i}.parquet"));
            write_parquet(&source, columns)?;
            table["source"] = json!({"type": "parquet", "paths": [source]});
            specs.push(table);
        }
        let config: GraphConfig = serde_json::from_value(json!({
            "dataset_name": "versions_edge_fold",
            "num_shards": 2,
            "tables": specs,
        }))?;
        let index = dir.path().join("index");
        let output = index.to_str().expect("utf-8 path");
        ingest_with_stats_from_source(
            config,
            None,
            output,
            Dest::Local,
            IngestOptions::default(),
            None,
            Some("{}"),
        )?;
        Ok(Self { dir, index })
    }

    fn build_i64(
        &self,
        table: &str,
        changes: &[Change],
        options: &VersionsOptions,
    ) -> Result<VersionsReport> {
        let path = self.dir.path().join(format!("{table}_audit.parquet"));
        write_parquet(&path, audit_columns_i64(changes))?;
        let spec = json!({
            "tables": {
                table: {"audit_log": audit_log_json(&path)}
            }
        });
        build_versions_with_options(
            &self.index,
            &HistorySpec::from_json(&spec.to_string())?,
            options,
        )
    }

    fn build_str(
        &self,
        table: &str,
        changes: &[StrChange],
        options: &VersionsOptions,
    ) -> Result<VersionsReport> {
        let path = self.dir.path().join(format!("{table}_audit_str.parquet"));
        write_parquet(&path, audit_columns_str(changes))?;
        let spec = json!({
            "tables": {
                table: {"audit_log": audit_log_json(&path)}
            }
        });
        build_versions_with_options(
            &self.index,
            &HistorySpec::from_json(&spec.to_string())?,
            options,
        )
    }

    fn open(&self) -> Result<GraphIndexReader> {
        GraphIndexReader::open(&self.index.join("index_metadata.json"), &self.index)
    }
}

fn node_i64(table: &TableReader, pk: i64) -> Result<u64> {
    table
        .node_id_from_pk(&Key::Int(pk as u64))?
        .ok_or_else(|| anyhow!("missing node pk {pk}"))
}

fn node_str(table: &TableReader, pk: &str) -> Result<u64> {
    table
        .node_id_from_pk(&Key::Bytes(pk.as_bytes().to_vec()))?
        .ok_or_else(|| anyhow!("missing node pk {pk}"))
}

fn forward_override(
    reader: &GraphIndexReader,
    rel_name: &str,
    src_table: &TableReader,
    src_node: u64,
    tau: i64,
) -> Result<Option<Option<(u64, u64)>>> {
    let rel = reader
        .edge_versions(rel_name)
        .ok_or_else(|| anyhow!("missing edge versions for {rel_name}"))?;
    let (shard_idx, local) = src_table
        .shard_for_node(src_node)
        .ok_or_else(|| anyhow!("missing shard for {src_node}"))?;
    let Some(shard) = rel.shard(shard_idx) else {
        return Ok(None);
    };
    shard.forward_override_at(local, tau)
}

fn reverse_edges_at(
    reader: &GraphIndexReader,
    rel_name: &str,
    dst_table: &TableReader,
    dst_node: u64,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
) -> Result<Option<Vec<(u64, u64)>>> {
    let rel = reader
        .edge_versions(rel_name)
        .ok_or_else(|| anyhow!("missing edge versions for {rel_name}"))?;
    let (shard_idx, local) = dst_table
        .shard_for_node(dst_node)
        .ok_or_else(|| anyhow!("missing shard for {dst_node}"))?;
    let Some(shard) = rel.shard(shard_idx) else {
        return Ok(None);
    };
    if !shard.contains(local)? {
        return Ok(None);
    }
    let mut out = Vec::new();
    shard.reverse_visit_at(local, tau, decoder, None, |src_id, sk| {
        out.push((src_id, sk));
        Ok(true)
    })?;
    Ok(Some(out))
}

fn base_csr_edges(table: &TableReader, node_id: u64, rel_name: &str) -> Result<Vec<(u64, u64)>> {
    let rel_idx = table
        .relations()
        .iter()
        .position(|r| r.name == rel_name)
        .ok_or_else(|| anyhow!("missing base relation {rel_name}"))?;
    let view = table.edges_for_node(node_id)?;
    let seg = &view.relation_segments()?[rel_idx];
    let has_sk = seg.layout.dest_sort_key_bits.is_some();
    let dst_bits = seg.layout.dst_bits as usize;
    let dst_mask = seg.layout.dst_mask;
    let sk_mask = seg.layout.dest_sort_key_mask.unwrap_or(0);
    let mut out = Vec::new();
    for chunk in seg.data.chunks_exact(seg.layout.entry_bytes) {
        let mut buf = [0u8; 16];
        buf[..seg.layout.entry_bytes].copy_from_slice(chunk);
        let raw = u128::from_le_bytes(buf);
        let dst = (raw as u64) & dst_mask;
        let sk = if has_sk {
            ((raw >> dst_bits) as u64) & sk_mask
        } else {
            0
        };
        out.push((dst, sk));
    }
    Ok(out)
}

fn snapshot_base_index_files(index_dir: &Path) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let meta_path = index_dir.join("index_metadata.json");
    files.insert(meta_path.clone(), fs::read(&meta_path)?);
    fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) -> Result<()> {
        if !dir.is_dir() {
            return Ok(());
        }
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                walk(&path, out)?;
            } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name == "edges.bin" || name == "offsets.bin" {
                    out.insert(path.clone(), fs::read(&path)?);
                }
            }
        }
        Ok(())
    }
    walk(&index_dir.join("nodes"), &mut files)?;
    assert!(!files.is_empty());
    Ok(files)
}

fn groups_and_members_fixture(bidirectional: bool) -> Result<Fixture> {
    let groups = (
        json!({
            "name": "groups",
            "primary_key": "id",
            "create_time": "created_at",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "created_at", "dtype": "timestamp"},
            ],
        }),
        vec![
            ("id", i64s(&[Some(10), Some(20), Some(30)])),
            ("created_at", ts_secs(&[1, 2, 3])),
        ],
    );
    let members = (
        json!({
            "name": "members",
            "primary_key": "id",
            "create_time": "joined_at",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "group_id", "dtype": "int64"},
                {"name": "joined_at", "dtype": "timestamp"},
            ],
            "fkeys": [
                {
                    "src_column": "group_id",
                    "dst_table": "groups",
                    "bidirectional": bidirectional,
                }
            ],
        }),
        vec![
            // Base (latest) state:
            // m1 -> g10 (multi-hop NULL -> 10 -> 20 -> NULL -> 10)
            // m2 -> g20 (single mutation 10 -> 20, with same-tick coalescing 10 -> 999 -> 20)
            // m3 -> g10 (unmutated; should stay on base CSR and appear in g10's reverse open list)
            // m4 -> g30 (unmutated; g30 is completely untouched and should stay on base CSR)
            ("id", i64s(&[Some(1), Some(2), Some(3), Some(4)])),
            ("group_id", i64s(&[Some(10), Some(20), Some(10), Some(30)])),
            ("joined_at", ts_secs(&[10, 10, 10, 10])),
        ],
    );
    Fixture::new(vec![groups, members])
}

#[test]
fn default_options_still_refuse_mutable_fkeys() -> Result<()> {
    let fx = groups_and_members_fixture(true)?;
    let path = fx.dir.path().join("members_audit.parquet");
    let changes = [(2, "group_id", Some("10"), Some("20"), 100_000)];
    write_parquet(&path, audit_columns_i64(&changes))?;
    let spec = HistorySpec::from_json(
        &json!({"tables": {"members": {"audit_log": audit_log_json(&path)}}}).to_string(),
    )?;

    let err = build_versions(&fx.index, &spec)
        .err()
        .ok_or_else(|| anyhow!("expected default build_versions to refuse FK mutation"))?;
    let report = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(report.status, VersionsStatus::Refused);
    assert!(report.refusals.contains_key(reasons::FOREIGN_KEY));
    assert!(!fx.index.join("versions").exists());
    Ok(())
}

#[test]
fn bidirectional_multi_hop_coalescing_fallthrough_and_base_immutability() -> Result<()> {
    let fx = groups_and_members_fixture(true)?;
    let base_before = snapshot_base_index_files(&fx.index)?;

    let changes = [
        // m1: NULL -> 10 at t=100, 10 -> 20 at t=200, 20 -> NULL at t=300, NULL -> 10 at t=400
        (1, "group_id", None, Some("10"), 100_000),
        (1, "group_id", Some("10"), Some("20"), 200_000),
        (1, "group_id", Some("20"), None, 300_000),
        (1, "group_id", None, Some("10"), 400_000),
        // m2: same-tick coalescing (149_100ms & 149_900ms both ceil to tick 150s):
        //     10 -> 30 (intermediate) -> 20 (final for tick 150)
        //     Note: g30 is NEVER committed in any tick, so g30 must remain UNTOUCHED!
        (2, "group_id", Some("10"), Some("30"), 149_100),
        (2, "group_id", Some("30"), Some("20"), 149_900),
    ];

    let report = fx.build_i64(
        "members",
        &changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fx.index)?;

    // Base index files must be byte-for-byte unchanged!
    let base_after = snapshot_base_index_files(&fx.index)?;
    assert_eq!(base_before, base_after);

    let reader = fx.open()?;
    let members = reader.table("members").unwrap();
    let groups = reader.table("groups").unwrap();
    let fwd_rel = "members_group_id_to_groups_id";
    let rev_rel = "members_group_id_to_groups_id_reverse";

    assert_eq!(
        reader.edge_versions(fwd_rel).unwrap().direction(),
        EdgeVersionDirection::Forward
    );
    assert_eq!(
        reader.edge_versions(rev_rel).unwrap().direction(),
        EdgeVersionDirection::Reverse
    );

    let m1 = node_i64(&members, 1)?;
    let m2 = node_i64(&members, 2)?;
    let m3 = node_i64(&members, 3)?;
    let m4 = node_i64(&members, 4)?;
    let g10 = node_i64(&groups, 10)?;
    let g20 = node_i64(&groups, 20)?;
    let g30 = node_i64(&groups, 30)?;

    // Forward: m1 timeline NULL -> g10@100 -> g20@200 -> NULL@300 -> g10@400
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 99)?, Some(None));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 100)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 199)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 200)?, Some(Some((g20, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 299)?, Some(Some((g20, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 300)?, Some(None));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 399)?, Some(None));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 400)?, Some(Some((g10, 0))));

    // Forward: m2 coalesced to g10 -> g20@150
    assert_eq!(forward_override(&reader, fwd_rel, &members, m2, 149)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m2, 150)?, Some(Some((g20, 0))));

    // Unmutated src rows m3, m4 must fall through (None = !contains)
    assert_eq!(forward_override(&reader, fwd_rel, &members, m3, 150)?, None);
    assert_eq!(forward_override(&reader, fwd_rel, &members, m4, 150)?, None);

    // Reverse: g30 was never committed in any tick, so g30 must fall through (None = !contains)
    assert_eq!(reverse_edges_at(&reader, rev_rel, &groups, g30, 150, None)?, None);

    // Reverse: g10 is touched; retains unmutated m3 forever + exact intervals for m1 and m2
    let mut g10_at_50 = reverse_edges_at(&reader, rev_rel, &groups, g10, 50, None)?.unwrap();
    g10_at_50.sort();
    let mut want_50 = vec![(m2, 0), (m3, 0)];
    want_50.sort();
    assert_eq!(g10_at_50, want_50);

    let mut g10_at_120 = reverse_edges_at(&reader, rev_rel, &groups, g10, 120, None)?.unwrap();
    g10_at_120.sort();
    let mut want_120 = vec![(m1, 0), (m2, 0), (m3, 0)];
    want_120.sort();
    assert_eq!(g10_at_120, want_120);

    let mut g10_at_150 = reverse_edges_at(&reader, rev_rel, &groups, g10, 150, None)?.unwrap();
    g10_at_150.sort();
    let mut want_150 = vec![(m1, 0), (m3, 0)];
    want_150.sort();
    assert_eq!(g10_at_150, want_150);

    let g10_at_250 = reverse_edges_at(&reader, rev_rel, &groups, g10, 250, None)?.unwrap();
    assert_eq!(g10_at_250, vec![(m3, 0)]);

    let mut g10_at_450 = reverse_edges_at(&reader, rev_rel, &groups, g10, 450, None)?.unwrap();
    g10_at_450.sort();
    let mut want_450 = vec![(m1, 0), (m3, 0)];
    want_450.sort();
    assert_eq!(g10_at_450, want_450);

    // Reverse: g20 has m2@[150, INF) and m1@[200, 300)
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups, g20, 149, None)?,
        Some(vec![])
    );
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups, g20, 150, None)?,
        Some(vec![(m2, 0)])
    );
    let mut g20_at_250 = reverse_edges_at(&reader, rev_rel, &groups, g20, 250, None)?.unwrap();
    g20_at_250.sort();
    let mut want_g20_250 = vec![(m1, 0), (m2, 0)];
    want_g20_250.sort();
    assert_eq!(g20_at_250, want_g20_250);
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups, g20, 300, None)?,
        Some(vec![(m2, 0)])
    );

    Ok(())
}

#[test]
fn forward_only_fk_emits_no_reverse_sidecar() -> Result<()> {
    let fx = groups_and_members_fixture(false)?;
    let changes = [(2, "group_id", Some("10"), Some("20"), 150_000)];
    fx.build_i64(
        "members",
        &changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;
    let reader = fx.open()?;
    let members = reader.table("members").unwrap();
    let groups = reader.table("groups").unwrap();
    let fwd_rel = "members_group_id_to_groups_id";
    let rev_rel = "members_group_id_to_groups_id_reverse";

    assert!(reader.edge_versions(fwd_rel).is_some());
    assert!(reader.edge_versions(rev_rel).is_none());

    let m2 = node_i64(&members, 2)?;
    let g10 = node_i64(&groups, 10)?;
    let g20 = node_i64(&groups, 20)?;
    assert_eq!(forward_override(&reader, fwd_rel, &members, m2, 149)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m2, 150)?, Some(Some((g20, 0))));
    Ok(())
}

#[test]
fn multi_fk_to_same_dst_and_self_referential_fk() -> Result<()> {
    let users = (
        json!({
            "name": "users",
            "primary_key": "id",
            "create_time": "created_at",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "manager_id", "dtype": "int64"},
                {"name": "created_at", "dtype": "timestamp"},
            ],
            "fkeys": [
                {"src_column": "manager_id", "dst_table": "users", "bidirectional": true}
            ],
        }),
        vec![
            ("id", i64s(&[Some(1), Some(2), Some(3)])),
            // Base: u1 -> u2 (was self-loop u1 -> u1), u2 -> NULL, u3 -> u2
            ("manager_id", i64s(&[Some(2), None, Some(2)])),
            ("created_at", ts_secs(&[1, 1, 1])),
        ],
    );
    let orders = (
        json!({
            "name": "orders",
            "primary_key": "id",
            "create_time": "order_ts",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "buyer_id", "dtype": "int64"},
                {"name": "seller_id", "dtype": "int64"},
                {"name": "order_ts", "dtype": "timestamp"},
            ],
            "fkeys": [
                {"src_column": "buyer_id", "dst_table": "users", "bidirectional": true},
                {"src_column": "seller_id", "dst_table": "users", "bidirectional": true},
            ],
        }),
        vec![
            ("id", i64s(&[Some(100), Some(101)])),
            // o100 buyer_id mutated 1 -> 2, seller_id untouched (3)
            // o101 untouched (buyer=1, seller=2)
            ("buyer_id", i64s(&[Some(2), Some(1)])),
            ("seller_id", i64s(&[Some(3), Some(2)])),
            ("order_ts", ts_secs(&[10, 10])),
        ],
    );

    let fx = Fixture::new(vec![users, orders])?;
    let users_audit = fx.dir.path().join("users_audit.parquet");
    let orders_audit = fx.dir.path().join("orders_audit.parquet");
    write_parquet(
        &users_audit,
        audit_columns_i64(&[(1, "manager_id", Some("1"), Some("2"), 50_000)]),
    )?;
    write_parquet(
        &orders_audit,
        audit_columns_i64(&[(100, "buyer_id", Some("1"), Some("2"), 80_000)]),
    )?;
    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {"audit_log": audit_log_json(&users_audit)},
                "orders": {"audit_log": audit_log_json(&orders_audit)},
            }
        })
        .to_string(),
    )?;
    let report = build_versions_with_options(
        &fx.index,
        &spec,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;
    assert_eq!(report.status, VersionsStatus::Ok);

    let reader = fx.open()?;
    let users_r = reader.table("users").unwrap();
    let orders_r = reader.table("orders").unwrap();
    let (u1, u2, u3) = (
        node_i64(&users_r, 1)?,
        node_i64(&users_r, 2)?,
        node_i64(&users_r, 3)?,
    );
    let (o100, o101) = (node_i64(&orders_r, 100)?, node_i64(&orders_r, 101)?);

    // Unmutated seller_id FK must NOT emit any edge sidecar relation!
    assert!(reader
        .edge_versions("orders_seller_id_to_users_id")
        .is_none());
    assert!(reader
        .edge_versions("orders_seller_id_to_users_id_reverse")
        .is_none());

    // buyer_id mutated: o100 goes u1 -> u2 at t=80
    let buyer_fwd = "orders_buyer_id_to_users_id";
    let buyer_rev = "orders_buyer_id_to_users_id_reverse";
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o100, 79)?, Some(Some((u1, 0))));
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o100, 80)?, Some(Some((u2, 0))));
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o101, 80)?, None);

    // u1 reverse buyer list: before 80 has o100 & unmutated o101; at 80 has only o101
    let mut u1_buyers_79 = reverse_edges_at(&reader, buyer_rev, &users_r, u1, 79, None)?.unwrap();
    u1_buyers_79.sort();
    let mut want = vec![(o100, 0), (o101, 0)];
    want.sort();
    assert_eq!(u1_buyers_79, want);
    assert_eq!(
        reverse_edges_at(&reader, buyer_rev, &users_r, u1, 80, None)?,
        Some(vec![(o101, 0)])
    );

    // Self-referential manager_id: u1 was self-loop u1->u1 before 50, then u1->u2 at 50
    let mgr_fwd = "users_manager_id_to_users_id";
    let mgr_rev = "users_manager_id_to_users_id_reverse";
    assert_eq!(forward_override(&reader, mgr_fwd, &users_r, u1, 49)?, Some(Some((u1, 0))));
    assert_eq!(forward_override(&reader, mgr_fwd, &users_r, u1, 50)?, Some(Some((u2, 0))));
    assert_eq!(
        reverse_edges_at(&reader, mgr_rev, &users_r, u1, 49, None)?,
        Some(vec![(u1, 0)])
    );
    assert_eq!(
        reverse_edges_at(&reader, mgr_rev, &users_r, u1, 50, None)?,
        Some(vec![])
    );
    assert_eq!(
        reverse_edges_at(&reader, mgr_rev, &users_r, u2, 49, None)?,
        Some(vec![(u3, 0)])
    );
    let mut u2_mgr_50 = reverse_edges_at(&reader, mgr_rev, &users_r, u2, 50, None)?.unwrap();
    u2_mgr_50.sort();
    let mut want_u2 = vec![(u1, 0), (u3, 0)];
    want_u2.sort();
    assert_eq!(u2_mgr_50, want_u2);
    Ok(())
}

#[test]
fn forward_and_reverse_dest_sort_keys_match_base_csr_and_order_correctly() -> Result<()> {
    let groups = (
        json!({
            "name": "groups",
            "primary_key": "id",
            "create_time": "created_at",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "created_at", "dtype": "timestamp"},
            ],
        }),
        vec![
            ("id", i64s(&[Some(10), Some(20)])),
            ("created_at", ts_secs(&[1_000, 2_000])),
        ],
    );
    let members = (
        json!({
            "name": "members",
            "primary_key": "id",
            "create_time": "joined_at",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "group_id", "dtype": "int64"},
                {"name": "joined_at", "dtype": "timestamp"},
            ],
            "fkeys": [
                {
                    "src_column": "group_id",
                    "dst_table": "groups",
                    "bidirectional": true,
                    "forward": {"time": {"table": "groups", "column": "created_at", "unit": "s"}},
                    "reverse": {"time": {"table": "members", "column": "joined_at", "unit": "s"}},
                }
            ],
        }),
        vec![
            ("id", i64s(&[Some(1), Some(2), Some(3)])),
            // Base: m1->g20 (was g10), m2->g20 (unmutated), m3->g10 (unmutated)
            ("group_id", i64s(&[Some(20), Some(20), Some(10)])),
            // Distinct create times so reverse sort order is strictly m2 (500) > m1 (300) > m3 (100)
            ("joined_at", ts_secs(&[300, 500, 100])),
        ],
    );

    let fx = Fixture::new(vec![groups, members])?;
    let changes = [(1, "group_id", Some("10"), Some("20"), 600_000)];
    fx.build_i64(
        "members",
        &changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;

    let reader = fx.open()?;
    let members_r = reader.table("members").unwrap();
    let groups_r = reader.table("groups").unwrap();
    let fwd_rel = "members_group_id_to_groups_id";
    let rev_rel = "members_group_id_to_groups_id_reverse";

    assert!(reader.edge_versions(fwd_rel).unwrap().has_sort_key());
    assert!(reader.edge_versions(rev_rel).unwrap().has_sort_key());

    let m1 = node_i64(&members_r, 1)?;
    let m2 = node_i64(&members_r, 2)?;
    let m3 = node_i64(&members_r, 3)?;
    let g10 = node_i64(&groups_r, 10)?;
    let g20 = node_i64(&groups_r, 20)?;

    // Verify forward sort keys match base CSR sort keys bit-for-bit!
    let base_m3_fwd = base_csr_edges(&members_r, m3, fwd_rel)?; // m3 -> g10
    let base_m2_fwd = base_csr_edges(&members_r, m2, fwd_rel)?; // m2 -> g20
    assert_eq!(base_m3_fwd.len(), 1);
    assert_eq!(base_m2_fwd.len(), 1);
    let expected_g10_sk = base_m3_fwd[0].1;
    let expected_g20_sk = base_m2_fwd[0].1;
    assert_ne!(expected_g10_sk, expected_g20_sk);

    assert_eq!(
        forward_override(&reader, fwd_rel, &members_r, m1, 599)?,
        Some(Some((g10, expected_g10_sk)))
    );
    assert_eq!(
        forward_override(&reader, fwd_rel, &members_r, m1, 600)?,
        Some(Some((g20, expected_g20_sk)))
    );

    // Verify reverse sort keys & descending order with SortKeyDecoder!
    let base_g20_rev = base_csr_edges(&groups_r, g20, rev_rel)?; // m2 (500) then m1 (300)
    let expected_m2_sk = base_g20_rev.iter().find(|&&(s, _)| s == m2).unwrap().1;
    let expected_m1_sk = base_g20_rev.iter().find(|&&(s, _)| s == m1).unwrap().1;
    let base_g10_rev = base_csr_edges(&groups_r, g10, rev_rel)?; // m3 (100)
    let expected_m3_sk = base_g10_rev.iter().find(|&&(s, _)| s == m3).unwrap().1;

    let rev_meta = reader
        .metadata()
        .edge_relations
        .iter()
        .find(|r| r.name == rev_rel)
        .unwrap();
    let rev_dec = SortKeyDecoder::new(rev_meta.dest_sort_key.as_ref().unwrap());

    // At tau=599: g10 has [m1 (300), m3 (100)] in descending sort key order; g20 has [m2 (500)]
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups_r, g10, 599, Some(&rev_dec))?,
        Some(vec![(m1, expected_m1_sk), (m3, expected_m3_sk)])
    );
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups_r, g20, 599, Some(&rev_dec))?,
        Some(vec![(m2, expected_m2_sk)])
    );
    // At tau=600: g10 has [m3 (100)]; g20 has [m2 (500), m1 (300)] in descending sort key order
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups_r, g10, 600, Some(&rev_dec))?,
        Some(vec![(m3, expected_m3_sk)])
    );
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups_r, g20, 600, Some(&rev_dec))?,
        Some(vec![(m2, expected_m2_sk), (m1, expected_m1_sk)])
    );
    // At tau=400 (< m2.joined_at=500): SortKeyDecoder skips m2 (sort key ts 500 > 400)!
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups_r, g20, 400, Some(&rev_dec))?,
        Some(vec![])
    );

    // Mutating the sort key column itself must STILL be refused even with allow_mutable_fkeys=true!
    let bad = [(1, "joined_at", Some("250"), Some("300"), 600_000)];
    let err = fx
        .build_i64(
            "members",
            &bad,
            &VersionsOptions {
                allow_mutable_fkeys: true,
                mem_budget_mb: None,
            },
        )
        .err()
        .ok_or_else(|| anyhow!("expected create_time/sort_key mutation to be refused"))?;
    let report = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(report.status, VersionsStatus::Refused);
    assert!(
        report.refusals.contains_key(reasons::CREATE_TIME)
            || report.refusals.contains_key(reasons::EDGE_SORT_KEY)
    );
    Ok(())
}

#[test]
fn orphan_historical_fk_target_maps_to_no_edge() -> Result<()> {
    let fx = groups_and_members_fixture(true)?;
    // m1 started pointing at deleted/orphan group 999, then moved to valid group 10 at t=200
    let changes = [(1, "group_id", Some("999"), Some("10"), 200_000)];
    fx.build_i64(
        "members",
        &changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;

    let reader = fx.open()?;
    let members = reader.table("members").unwrap();
    let groups = reader.table("groups").unwrap();
    let fwd_rel = "members_group_id_to_groups_id";
    let rev_rel = "members_group_id_to_groups_id_reverse";

    let m1 = node_i64(&members, 1)?;
    let m3 = node_i64(&members, 3)?;
    let g10 = node_i64(&groups, 10)?;

    // Before t=200: orphan 999 maps to NULL_DST (Some(None) = no edge)
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 199)?, Some(None));
    assert_eq!(forward_override(&reader, fwd_rel, &members, m1, 200)?, Some(Some((g10, 0))));

    // Reverse on g10: before 200 has only unmutated m3; at 200 has both m1 and m3
    assert_eq!(
        reverse_edges_at(&reader, rev_rel, &groups, g10, 199, None)?,
        Some(vec![(m3, 0)])
    );
    let mut at_200 = reverse_edges_at(&reader, rev_rel, &groups, g10, 200, None)?.unwrap();
    at_200.sort();
    let mut want = vec![(m1, 0), (m3, 0)];
    want.sort();
    assert_eq!(at_200, want);
    Ok(())
}

#[test]
fn negative_int64_and_string_primary_keys_resolve_accurately() -> Result<()> {
    // 1. Negative signed Int64 PKs (-100, -50, -1)
    let neg_groups = (
        json!({
            "name": "neg_groups",
            "primary_key": "id",
            "columns": [{"name": "id", "dtype": "int64"}],
        }),
        vec![("id", i64s(&[Some(-100), Some(-50), Some(-1)]))],
    );
    let neg_members = (
        json!({
            "name": "neg_members",
            "primary_key": "id",
            "create_time": "ts",
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "group_id", "dtype": "int64"},
                {"name": "ts", "dtype": "timestamp"},
            ],
            "fkeys": [
                {"src_column": "group_id", "dst_table": "neg_groups", "bidirectional": true}
            ],
        }),
        vec![
            ("id", i64s(&[Some(-10), Some(-20)])),
            ("group_id", i64s(&[Some(-50), Some(-100)])),
            ("ts", ts_secs(&[1, 1])),
        ],
    );

    let fx_neg = Fixture::new(vec![neg_groups, neg_members])?;
    let neg_changes = [
        (-10, "group_id", Some("-100"), Some("-1"), 100_000),
        (-10, "group_id", Some("-1"), Some("-50"), 200_000),
    ];
    fx_neg.build_i64(
        "neg_members",
        &neg_changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;

    let reader = fx_neg.open()?;
    let m_r = reader.table("neg_members").unwrap();
    let g_r = reader.table("neg_groups").unwrap();
    let fwd = "neg_members_group_id_to_neg_groups_id";
    let rev = "neg_members_group_id_to_neg_groups_id_reverse";

    let m_neg10 = node_i64(&m_r, -10)?;
    let m_neg20 = node_i64(&m_r, -20)?;
    let g_neg100 = node_i64(&g_r, -100)?;
    let g_neg50 = node_i64(&g_r, -50)?;
    let g_neg1 = node_i64(&g_r, -1)?;

    assert_eq!(forward_override(&reader, fwd, &m_r, m_neg10, 50)?, Some(Some((g_neg100, 0))));
    assert_eq!(forward_override(&reader, fwd, &m_r, m_neg10, 150)?, Some(Some((g_neg1, 0))));
    assert_eq!(forward_override(&reader, fwd, &m_r, m_neg10, 250)?, Some(Some((g_neg50, 0))));

    let mut g100_50 = reverse_edges_at(&reader, rev, &g_r, g_neg100, 50, None)?.unwrap();
    g100_50.sort();
    let mut want = vec![(m_neg10, 0), (m_neg20, 0)];
    want.sort();
    assert_eq!(g100_50, want);
    assert_eq!(
        reverse_edges_at(&reader, rev, &g_r, g_neg100, 150, None)?,
        Some(vec![(m_neg20, 0)])
    );
    assert_eq!(
        reverse_edges_at(&reader, rev, &g_r, g_neg1, 150, None)?,
        Some(vec![(m_neg10, 0)])
    );
    assert_eq!(
        reverse_edges_at(&reader, rev, &g_r, g_neg50, 250, None)?,
        Some(vec![(m_neg10, 0)])
    );

    // 2. String PKs ("grp-alpha", "grp-beta")
    let str_groups = (
        json!({
            "name": "str_groups",
            "primary_key": "code",
            "columns": [{"name": "code", "dtype": "string"}],
        }),
        vec![("code", strs(&[Some("grp-alpha"), Some("grp-beta")]))],
    );
    let str_members = (
        json!({
            "name": "str_members",
            "primary_key": "uid",
            "create_time": "ts",
            "columns": [
                {"name": "uid", "dtype": "string"},
                {"name": "group_code", "dtype": "string"},
                {"name": "ts", "dtype": "timestamp"},
            ],
            "fkeys": [
                {"src_column": "group_code", "dst_table": "str_groups", "bidirectional": true}
            ],
        }),
        vec![
            ("uid", strs(&[Some("u-1"), Some("u-2")])),
            ("group_code", strs(&[Some("grp-beta"), Some("grp-alpha")])),
            ("ts", ts_secs(&[1, 1])),
        ],
    );

    let fx_str = Fixture::new(vec![str_groups, str_members])?;
    let str_changes = [("u-1", "group_code", Some("grp-alpha"), Some("grp-beta"), 300_000)];
    fx_str.build_str(
        "str_members",
        &str_changes,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;

    let reader_s = fx_str.open()?;
    let sm_r = reader_s.table("str_members").unwrap();
    let sg_r = reader_s.table("str_groups").unwrap();
    let sfwd = "str_members_group_code_to_str_groups_code";
    let srev = "str_members_group_code_to_str_groups_code_reverse";

    let u1 = node_str(&sm_r, "u-1")?;
    let u2 = node_str(&sm_r, "u-2")?;
    let ga = node_str(&sg_r, "grp-alpha")?;
    let gb = node_str(&sg_r, "grp-beta")?;

    assert_eq!(forward_override(&reader_s, sfwd, &sm_r, u1, 299)?, Some(Some((ga, 0))));
    assert_eq!(forward_override(&reader_s, sfwd, &sm_r, u1, 300)?, Some(Some((gb, 0))));
    assert_eq!(forward_override(&reader_s, sfwd, &sm_r, u2, 300)?, None);

    let mut ga_299 = reverse_edges_at(&reader_s, srev, &sg_r, ga, 299, None)?.unwrap();
    ga_299.sort();
    let mut want_s = vec![(u1, 0), (u2, 0)];
    want_s.sort();
    assert_eq!(ga_299, want_s);
    assert_eq!(
        reverse_edges_at(&reader_s, srev, &sg_r, ga, 300, None)?,
        Some(vec![(u2, 0)])
    );
    assert_eq!(
        reverse_edges_at(&reader_s, srev, &sg_r, gb, 299, None)?,
        Some(vec![])
    );
    assert_eq!(
        reverse_edges_at(&reader_s, srev, &sg_r, gb, 300, None)?,
        Some(vec![(u1, 0)])
    );
    Ok(())
}

fn collect_tree_bytes(root: &Path) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut out = BTreeMap::new();
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) -> Result<()> {
        for entry in fs::read_dir(cur)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out)?;
            } else {
                let rel = path.strip_prefix(base)?.to_path_buf();
                out.insert(rel, fs::read(&path)?);
            }
        }
        Ok(())
    }
    if root.exists() {
        walk(root, root, &mut out)?;
    }
    Ok(out)
}

fn assert_no_temp_entries(index_dir: &Path) -> Result<()> {
    for entry in fs::read_dir(index_dir)? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        assert!(
            !name.starts_with(".versions-") && !name.starts_with(".edge-"),
            "leftover temp/spill entry in {}: {name}",
            index_dir.display()
        );
    }
    Ok(())
}

#[test]
fn forced_lz4_spill_matches_unspilled_bit_exact_and_rolls_back_on_refusal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let n_groups = 40i64;
    let n_tickets = 400i64;

    let groups_path = dir.path().join("groups.parquet");
    write_parquet(
        &groups_path,
        vec![
            ("id", i64s(&(1..=n_groups).map(Some).collect::<Vec<_>>())),
            (
                "name",
                Arc::new(StringArray::from_iter_values(
                    (1..=n_groups).map(|g| format!("group-{g}")),
                )),
            ),
        ],
    )?;

    let final_notes: Vec<String> = (1..=n_tickets)
        .map(|t| format!("final-note-{t:04}-{}", "Z".repeat(480)))
        .collect();
    let final_tiers: Vec<String> = (1..=n_tickets)
        .map(|t| format!("tier-{}", t % 5))
        .collect();
    let final_groups: Vec<Option<i64>> = (1..=n_tickets)
        .map(|t| {
            if t % 17 == 0 {
                None
            } else {
                Some(((t * 7) % n_groups) + 1)
            }
        })
        .collect();

    let tickets_path = dir.path().join("tickets.parquet");
    write_parquet(
        &tickets_path,
        vec![
            ("id", i64s(&(1..=n_tickets).map(Some).collect::<Vec<_>>())),
            ("group_id", i64s(&final_groups)),
            (
                "tier",
                Arc::new(StringArray::from_iter_values(final_tiers.iter().map(String::as_str))),
            ),
            (
                "notes",
                Arc::new(StringArray::from_iter_values(final_notes.iter().map(String::as_str))),
            ),
            ("created_at", ts_secs(&vec![10; n_tickets as usize])),
        ],
    )?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "versions_forced_spill",
        "num_shards": 4,
        "tables": [
            {
                "name": "groups",
                "primary_key": "id",
                "columns": [
                    {"name": "id", "dtype": "int64"},
                    {"name": "name", "dtype": "string"},
                ],
                "source": {"type": "parquet", "paths": [groups_path]},
            },
            {
                "name": "tickets",
                "primary_key": "id",
                "create_time": "created_at",
                "columns": [
                    {"name": "id", "dtype": "int64"},
                    {"name": "group_id", "dtype": "int64"},
                    {"name": "tier", "dtype": "string", "semantic_type": "categorical"},
                    {"name": "notes", "dtype": "string"},
                    {"name": "created_at", "dtype": "timestamp"},
                ],
                "fkeys": [
                    {"src_column": "group_id", "dst_table": "groups", "bidirectional": true}
                ],
                "source": {"type": "parquet", "paths": [tickets_path]},
            },
        ],
    }))?;

    let index_dir = dir.path().join("index");
    let ingest_opts = IngestOptions {
        col_stats: true,
        ..IngestOptions::default()
    };
    ingest_with_stats_from_source(
        config,
        None,
        index_dir.to_str().expect("utf-8 path"),
        Dest::Local,
        ingest_opts,
        None,
        Some("{}"),
    )?;

    // Build > 3.5 MiB of audit changes across 4 shards (multiple row groups, mutated FKs,
    // categorical vocab, and long note payloads) so mem_budget_mb=Some(1) forces multi-bucket spill.
    let mut keys: Vec<i64> = Vec::new();
    let mut cols: Vec<String> = Vec::new();
    let mut olds: Vec<Option<String>> = Vec::new();
    let mut news: Vec<Option<String>> = Vec::new();
    let mut times: Vec<i64> = Vec::new();

    for t in 1..=n_tickets {
        let g0 = Some((t % n_groups) + 1);
        let g1 = if t % 11 == 0 { None } else { Some(((t * 3) % n_groups) + 1) };
        let g2 = final_groups[(t - 1) as usize];

        // 2 FK mutations
        keys.push(t);
        cols.push("group_id".into());
        olds.push(g0.map(|v| v.to_string()));
        news.push(g1.map(|v| v.to_string()));
        times.push(100_000);

        keys.push(t);
        cols.push("group_id".into());
        olds.push(g1.map(|v| v.to_string()));
        news.push(g2.map(|v| v.to_string()));
        times.push(200_000);

        // 2 categorical tier mutations
        keys.push(t);
        cols.push("tier".into());
        olds.push(Some(format!("hist-tier-{}", t % 7)));
        news.push(Some(format!("mid-tier-{}", t % 6)));
        times.push(100_000);

        keys.push(t);
        cols.push("tier".into());
        olds.push(Some(format!("mid-tier-{}", t % 6)));
        news.push(Some(final_tiers[(t - 1) as usize].clone()));
        times.push(200_000);

        // 4 large note mutations (~4 KiB per ticket => ~1.6 MiB raw, ~3.5 MiB with old+new)
        let mut prev = format!("init-note-{t:04}-{}", "A".repeat(480));
        for step in 1..=4 {
            let next = if step == 4 {
                final_notes[(t - 1) as usize].clone()
            } else {
                let ch = match step {
                    1 => "B",
                    2 => "C",
                    _ => "D",
                };
                format!("step{step}-note-{t:04}-{}", ch.repeat(480))
            };
            keys.push(t);
            cols.push("notes".into());
            olds.push(Some(prev));
            news.push(Some(next.clone()));
            times.push((50 + step * 50) * 1_000);
            prev = next;
        }
    }

    let write_audit = |path: &Path,
                       keys: &[i64],
                       cols: &[String],
                       olds: &[Option<String>],
                       news: &[Option<String>],
                       times: &[i64]|
     -> Result<()> {
        let mut writer: Option<ArrowWriter<fs::File>> = None;
        let chunk_size = 512;
        for start in (0..keys.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(keys.len());
            let columns: Vec<(&str, ArrayRef, bool)> = vec![
                ("key", Arc::new(Int64Array::from(keys[start..end].to_vec())), true),
                (
                    "column",
                    Arc::new(StringArray::from_iter_values(cols[start..end].iter().map(String::as_str))),
                    true,
                ),
                (
                    "old_value",
                    Arc::new(StringArray::from(
                        olds[start..end].iter().map(|s| s.as_deref()).collect::<Vec<_>>(),
                    )),
                    true,
                ),
                (
                    "new_value",
                    Arc::new(StringArray::from(
                        news[start..end].iter().map(|s| s.as_deref()).collect::<Vec<_>>(),
                    )),
                    true,
                ),
                (
                    "changed_at",
                    Arc::new(TimestampMillisecondArray::from(times[start..end].to_vec())),
                    true,
                ),
            ];
            let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
            let w = match writer.as_mut() {
                Some(w) => w,
                None => writer.insert(ArrowWriter::try_new(
                    fs::File::create(path)?,
                    batch.schema(),
                    None,
                )?),
            };
            w.write(&batch)?;
        }
        if let Some(w) = writer {
            w.close()?;
        }
        Ok(())
    };

    let audit_path = dir.path().join("audit.parquet");
    write_audit(&audit_path, &keys, &cols, &olds, &news, &times)?;
    let spec = HistorySpec::from_json(
        &json!({ "tables": { "tickets": { "audit_log": audit_log_json(&audit_path) } } }).to_string(),
    )?;

    // Run 1: Unspilled (default 512 MiB budget).
    let unspilled_report = build_versions_with_options(
        &index_dir,
        &spec,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: None,
        },
    )?;
    assert_eq!(unspilled_report.status, VersionsStatus::Ok);
    assert_no_temp_entries(&index_dir)?;
    verify_snapshot_integrity(&index_dir)?;
    let unspilled_tree = collect_tree_bytes(&index_dir.join("versions"))?;
    let unspilled_col_stats = fs::read(index_dir.join("col_stats.json"))?;
    assert!(
        unspilled_tree
            .keys()
            .any(|p| p.starts_with("_edges") && p.ends_with("manifest.json")),
        "expected versions/_edges/manifest.json"
    );

    // Run 2: Forced multi-bucket LZ4 spill (1 MiB budget).
    let spilled_report = build_versions_with_options(
        &index_dir,
        &spec,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: Some(1),
        },
    )?;
    assert_eq!(spilled_report, unspilled_report);
    assert_no_temp_entries(&index_dir)?;
    verify_snapshot_integrity(&index_dir)?;
    let spilled_tree = collect_tree_bytes(&index_dir.join("versions"))?;
    let spilled_col_stats = fs::read(index_dir.join("col_stats.json"))?;
    assert_eq!(
        spilled_tree, unspilled_tree,
        "spilled versions/ and versions/_edges/ must be bit-exact with unspilled build"
    );
    assert_eq!(spilled_col_stats, unspilled_col_stats);

    // Run 3: Refusal rollback under forced 1 MiB spill — corrupt final note of last ticket
    // so Pass 1 spills cleanly and Pass 2 refuses with LAST_VALUE_MISMATCH.
    let bad_audit_path = dir.path().join("bad_audit.parquet");
    let mut bad_news = news;
    let last_idx = bad_news.len() - 1;
    bad_news[last_idx] = Some(format!("wrong-final-note-{}", "X".repeat(480)));
    write_audit(&bad_audit_path, &keys, &cols, &olds, &bad_news, &times)?;
    let bad_spec = HistorySpec::from_json(
        &json!({ "tables": { "tickets": { "audit_log": audit_log_json(&bad_audit_path) } } })
            .to_string(),
    )?;

    let err = build_versions_with_options(
        &index_dir,
        &bad_spec,
        &VersionsOptions {
            allow_mutable_fkeys: true,
            mem_budget_mb: Some(1),
        },
    )
    .expect_err("corrupted final value must refuse even under forced spill");
    let gate_report = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(gate_report.status, VersionsStatus::Refused);
    assert!(
        gate_report.refusals.contains_key(reasons::LAST_VALUE_MISMATCH),
        "expected LAST_VALUE_MISMATCH, got {:?}",
        gate_report.refusals.keys().collect::<Vec<_>>()
    );
    // Existing versions/ and col_stats.json must remain untouched, with zero leftover temp/spill files!
    assert_no_temp_entries(&index_dir)?;
    assert_eq!(collect_tree_bytes(&index_dir.join("versions"))?, unspilled_tree);
    assert_eq!(fs::read(index_dir.join("col_stats.json"))?, unspilled_col_stats);
    verify_snapshot_integrity(&index_dir)?;
    Ok(())
}
