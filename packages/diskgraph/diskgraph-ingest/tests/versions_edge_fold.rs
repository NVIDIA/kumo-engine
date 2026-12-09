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

const FWD_REL: &str = "members_group_id_to_groups_id";
const REV_REL: &str = "members_group_id_to_groups_id_reverse";

struct Fixture {
    dir: TempDir,
    index: PathBuf,
}

fn mut_fk_opts(mem_budget_mb: Option<usize>) -> VersionsOptions {
    VersionsOptions { allow_mutable_fkeys: true, mem_budget_mb }
}

fn table_spec(
    name: &str,
    pk: &str,
    create_time: Option<&str>,
    cols: &[(&str, &str)],
    fkeys: Vec<Value>,
) -> Value {
    let mut spec = json!({
        "name": name,
        "primary_key": pk,
        "columns": cols.iter().map(|&(n, d)| json!({"name": n, "dtype": d})).collect::<Vec<_>>(),
    });
    if let Some(ct) = create_time {
        spec["create_time"] = json!(ct);
    }
    if !fkeys.is_empty() {
        spec["fkeys"] = Value::Array(fkeys);
    }
    spec
}

fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) -> Result<()> {
    let cols = columns.into_iter().map(|(name, array)| (name, array, true));
    let batch = RecordBatch::try_from_iter_with_nullable(cols)?;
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

fn audit_columns(key_col: ArrayRef, rest: &[(&str, Option<&str>, Option<&str>, i64)]) -> Vec<(&'static str, ArrayRef)> {
    vec![
        ("key", key_col),
        ("column", Arc::new(StringArray::from_iter_values(rest.iter().map(|c| c.0)))),
        ("old_value", Arc::new(StringArray::from(rest.iter().map(|c| c.1).collect::<Vec<_>>()))),
        ("new_value", Arc::new(StringArray::from(rest.iter().map(|c| c.2).collect::<Vec<_>>()))),
        ("changed_at", Arc::new(TimestampMillisecondArray::from(rest.iter().map(|c| c.3).collect::<Vec<_>>()))),
    ]
}

fn audit_columns_i64(changes: &[Change]) -> Vec<(&'static str, ArrayRef)> {
    let keys: Vec<i64> = changes.iter().map(|c| c.0).collect();
    let rest: Vec<_> = changes.iter().map(|c| (c.1, c.2, c.3, c.4)).collect();
    audit_columns(Arc::new(Int64Array::from(keys)), &rest)
}

fn audit_columns_str(changes: &[StrChange]) -> Vec<(&'static str, ArrayRef)> {
    let keys: Vec<&str> = changes.iter().map(|c| c.0).collect();
    let rest: Vec<_> = changes.iter().map(|c| (c.1, c.2, c.3, c.4)).collect();
    audit_columns(Arc::new(StringArray::from(keys)), &rest)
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
        Self::new_with_opts(tables, 2, IngestOptions::default())
    }

    fn new_with_opts(
        tables: Vec<(Value, Vec<(&str, ArrayRef)>)>,
        num_shards: usize,
        ingest_opts: IngestOptions,
    ) -> Result<Self> {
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
            "num_shards": num_shards,
            "tables": specs,
        }))?;
        let index = dir.path().join("index");
        ingest_with_stats_from_source(
            config,
            None,
            index.to_str().expect("utf-8 path"),
            Dest::Local,
            ingest_opts,
            None,
            Some("{}"),
        )?;
        Ok(Self { dir, index })
    }

    fn build_from_parquet(
        &self,
        table: &str,
        audit_path: &Path,
        options: &VersionsOptions,
    ) -> Result<VersionsReport> {
        let spec = json!({ "tables": { table: {"audit_log": audit_log_json(audit_path)} } });
        build_versions_with_options(&self.index, &HistorySpec::from_json(&spec.to_string())?, options)
    }

    fn build_i64(&self, table: &str, changes: &[Change], options: &VersionsOptions) -> Result<VersionsReport> {
        let path = self.dir.path().join(format!("{table}_audit.parquet"));
        write_parquet(&path, audit_columns_i64(changes))?;
        self.build_from_parquet(table, &path, options)
    }

    fn build_str(&self, table: &str, changes: &[StrChange], options: &VersionsOptions) -> Result<VersionsReport> {
        let path = self.dir.path().join(format!("{table}_audit_str.parquet"));
        write_parquet(&path, audit_columns_str(changes))?;
        self.build_from_parquet(table, &path, options)
    }

    fn open(&self) -> Result<GraphIndexReader> {
        GraphIndexReader::open(&self.index.join("index_metadata.json"), &self.index)
    }
}

fn node_i64(table: &TableReader, pk: i64) -> Result<u64> {
    table.node_id_from_pk(&Key::Int(pk as u64))?.ok_or_else(|| anyhow!("missing pk {pk}"))
}

fn node_str(table: &TableReader, pk: &str) -> Result<u64> {
    table.node_id_from_pk(&Key::Bytes(pk.as_bytes().to_vec()))?.ok_or_else(|| anyhow!("missing pk {pk}"))
}

fn forward_override(
    reader: &GraphIndexReader,
    rel_name: &str,
    src_table: &TableReader,
    src_node: u64,
    tau: i64,
) -> Result<Option<Option<(u64, u64)>>> {
    let rel = reader.edge_versions(rel_name).ok_or_else(|| anyhow!("missing {rel_name}"))?;
    let (shard_idx, local) = src_table.shard_for_node(src_node).ok_or_else(|| anyhow!("missing shard"))?;
    match rel.shard(shard_idx) {
        Some(shard) => shard.forward_override_at(local, tau),
        None => Ok(None),
    }
}

fn reverse_edges_at(
    reader: &GraphIndexReader,
    rel_name: &str,
    dst_table: &TableReader,
    dst_node: u64,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
) -> Result<Option<Vec<(u64, u64)>>> {
    let rel = reader.edge_versions(rel_name).ok_or_else(|| anyhow!("missing {rel_name}"))?;
    let (shard_idx, local) = dst_table.shard_for_node(dst_node).ok_or_else(|| anyhow!("missing shard"))?;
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

fn assert_rev_unordered(
    reader: &GraphIndexReader,
    rel: &str,
    dst_table: &TableReader,
    dst_node: u64,
    tau: i64,
    want: &[(u64, u64)],
) -> Result<()> {
    let mut got = reverse_edges_at(reader, rel, dst_table, dst_node, tau, None)?
        .ok_or_else(|| anyhow!("expected touched reverse node at tau={tau}"))?;
    got.sort();
    let mut expected = want.to_vec();
    expected.sort();
    assert_eq!(got, expected, "rel={rel} dst={dst_node} tau={tau}");
    Ok(())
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
    let sk_mask = seg.layout.dest_sort_key_mask.unwrap_or(0);
    Ok(seg
        .data
        .chunks_exact(seg.layout.entry_bytes)
        .map(|chunk| {
            let mut buf = [0u8; 16];
            buf[..seg.layout.entry_bytes].copy_from_slice(chunk);
            let raw = u128::from_le_bytes(buf);
            let dst = (raw as u64) & seg.layout.dst_mask;
            let sk = if has_sk { ((raw >> seg.layout.dst_bits) as u64) & sk_mask } else { 0 };
            (dst, sk)
        })
        .collect())
}

fn collect_files<F: Fn(&Path) -> bool>(root: &Path, filter: &F) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut out = BTreeMap::new();
    fn walk<F: Fn(&Path) -> bool>(
        base: &Path,
        cur: &Path,
        filter: &F,
        out: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> Result<()> {
        if !cur.is_dir() {
            return Ok(());
        }
        for entry in fs::read_dir(cur)? {
            let path = entry?.path();
            if path.is_dir() {
                walk(base, &path, filter, out)?;
            } else if filter(&path) {
                out.insert(path.strip_prefix(base)?.to_path_buf(), fs::read(&path)?);
            }
        }
        Ok(())
    }
    walk(root, root, filter, &mut out)?;
    Ok(out)
}

fn snapshot_base_index_files(index_dir: &Path) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
    let mut files = collect_files(&index_dir.join("nodes"), &|p| {
        matches!(p.file_name().and_then(|n| n.to_str()), Some("edges.bin" | "offsets.bin"))
    })?;
    files.insert(PathBuf::from("index_metadata.json"), fs::read(index_dir.join("index_metadata.json"))?);
    assert!(files.len() > 1);
    Ok(files)
}

fn assert_no_temp_entries(index_dir: &Path) -> Result<()> {
    for entry in fs::read_dir(index_dir)? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        assert!(!name.starts_with(".versions-") && !name.starts_with(".edge-"), "leftover temp: {name}");
    }
    Ok(())
}

fn groups_and_members_fixture(bidirectional: bool) -> Result<Fixture> {
    Fixture::new(vec![
        (
            table_spec("groups", "id", Some("created_at"), &[("id", "int64"), ("created_at", "timestamp")], vec![]),
            vec![("id", i64s(&[Some(10), Some(20), Some(30)])), ("created_at", ts_secs(&[1, 2, 3]))],
        ),
        (
            table_spec(
                "members",
                "id",
                Some("joined_at"),
                &[("id", "int64"), ("group_id", "int64"), ("joined_at", "timestamp")],
                vec![json!({"src_column": "group_id", "dst_table": "groups", "bidirectional": bidirectional})],
            ),
            vec![
                ("id", i64s(&[Some(1), Some(2), Some(3), Some(4)])),
                ("group_id", i64s(&[Some(10), Some(20), Some(10), Some(30)])),
                ("joined_at", ts_secs(&[10, 10, 10, 10])),
            ],
        ),
    ])
}

#[test]
fn default_options_still_refuse_mutable_fkeys() -> Result<()> {
    let fx = groups_and_members_fixture(true)?;
    let path = fx.dir.path().join("members_audit.parquet");
    write_parquet(&path, audit_columns_i64(&[(2, "group_id", Some("10"), Some("20"), 100_000)]))?;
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
        // m1: NULL -> 10@100 -> 20@200 -> NULL@300 -> 10@400
        (1, "group_id", None, Some("10"), 100_000),
        (1, "group_id", Some("10"), Some("20"), 200_000),
        (1, "group_id", Some("20"), None, 300_000),
        (1, "group_id", None, Some("10"), 400_000),
        // m2: same-tick coalescing 10 -> 30 -> 20 at tick 150s (g30 stays untouched)
        (2, "group_id", Some("10"), Some("30"), 149_100),
        (2, "group_id", Some("30"), Some("20"), 149_900),
    ];
    let report = fx.build_i64("members", &changes, &mut_fk_opts(None))?;
    assert_eq!(report.status, VersionsStatus::Ok);
    verify_snapshot_integrity(&fx.index)?;
    assert_eq!(base_before, snapshot_base_index_files(&fx.index)?);

    let reader = fx.open()?;
    let (members, groups) = (reader.table("members").unwrap(), reader.table("groups").unwrap());
    assert_eq!(reader.edge_versions(FWD_REL).unwrap().direction(), EdgeVersionDirection::Forward);
    assert_eq!(reader.edge_versions(REV_REL).unwrap().direction(), EdgeVersionDirection::Reverse);

    let (m1, m2, m3, m4) = (node_i64(&members, 1)?, node_i64(&members, 2)?, node_i64(&members, 3)?, node_i64(&members, 4)?);
    let (g10, g20, g30) = (node_i64(&groups, 10)?, node_i64(&groups, 20)?, node_i64(&groups, 30)?);

    for &(node, tau, want) in &[
        (m1, 99, Some(None)),
        (m1, 100, Some(Some((g10, 0)))),
        (m1, 199, Some(Some((g10, 0)))),
        (m1, 200, Some(Some((g20, 0)))),
        (m1, 299, Some(Some((g20, 0)))),
        (m1, 300, Some(None)),
        (m1, 399, Some(None)),
        (m1, 400, Some(Some((g10, 0)))),
        (m2, 149, Some(Some((g10, 0)))),
        (m2, 150, Some(Some((g20, 0)))),
        (m3, 150, None),
        (m4, 150, None),
    ] {
        assert_eq!(forward_override(&reader, FWD_REL, &members, node, tau)?, want);
    }

    assert_eq!(reverse_edges_at(&reader, REV_REL, &groups, g30, 150, None)?, None);
    for &(dst, tau, want) in &[
        (g10, 50, &[(m2, 0), (m3, 0)][..]),
        (g10, 120, &[(m1, 0), (m2, 0), (m3, 0)]),
        (g10, 150, &[(m1, 0), (m3, 0)]),
        (g10, 250, &[(m3, 0)]),
        (g10, 450, &[(m1, 0), (m3, 0)]),
        (g20, 149, &[]),
        (g20, 150, &[(m2, 0)]),
        (g20, 250, &[(m1, 0), (m2, 0)]),
        (g20, 300, &[(m2, 0)]),
    ] {
        assert_rev_unordered(&reader, REV_REL, &groups, dst, tau, want)?;
    }
    Ok(())
}

#[test]
fn forward_only_fk_emits_no_reverse_sidecar() -> Result<()> {
    let fx = groups_and_members_fixture(false)?;
    fx.build_i64("members", &[(2, "group_id", Some("10"), Some("20"), 150_000)], &mut_fk_opts(None))?;
    let reader = fx.open()?;
    let (members, groups) = (reader.table("members").unwrap(), reader.table("groups").unwrap());
    assert!(reader.edge_versions(FWD_REL).is_some() && reader.edge_versions(REV_REL).is_none());

    let (m2, g10, g20) = (node_i64(&members, 2)?, node_i64(&groups, 10)?, node_i64(&groups, 20)?);
    assert_eq!(forward_override(&reader, FWD_REL, &members, m2, 149)?, Some(Some((g10, 0))));
    assert_eq!(forward_override(&reader, FWD_REL, &members, m2, 150)?, Some(Some((g20, 0))));
    Ok(())
}

#[test]
fn multi_fk_to_same_dst_and_self_referential_fk() -> Result<()> {
    let fx = Fixture::new(vec![
        (
            table_spec(
                "users",
                "id",
                Some("created_at"),
                &[("id", "int64"), ("manager_id", "int64"), ("created_at", "timestamp")],
                vec![json!({"src_column": "manager_id", "dst_table": "users", "bidirectional": true})],
            ),
            vec![
                ("id", i64s(&[Some(1), Some(2), Some(3)])),
                ("manager_id", i64s(&[Some(2), None, Some(2)])),
                ("created_at", ts_secs(&[1, 1, 1])),
            ],
        ),
        (
            table_spec(
                "orders",
                "id",
                Some("order_ts"),
                &[("id", "int64"), ("buyer_id", "int64"), ("seller_id", "int64"), ("order_ts", "timestamp")],
                vec![
                    json!({"src_column": "buyer_id", "dst_table": "users", "bidirectional": true}),
                    json!({"src_column": "seller_id", "dst_table": "users", "bidirectional": true}),
                ],
            ),
            vec![
                ("id", i64s(&[Some(100), Some(101)])),
                ("buyer_id", i64s(&[Some(2), Some(1)])),
                ("seller_id", i64s(&[Some(3), Some(2)])),
                ("order_ts", ts_secs(&[10, 10])),
            ],
        ),
    ])?;

    let users_audit = fx.dir.path().join("users_audit.parquet");
    let orders_audit = fx.dir.path().join("orders_audit.parquet");
    write_parquet(&users_audit, audit_columns_i64(&[(1, "manager_id", Some("1"), Some("2"), 50_000)]))?;
    write_parquet(&orders_audit, audit_columns_i64(&[(100, "buyer_id", Some("1"), Some("2"), 80_000)]))?;
    let spec = HistorySpec::from_json(
        &json!({
            "tables": {
                "users": {"audit_log": audit_log_json(&users_audit)},
                "orders": {"audit_log": audit_log_json(&orders_audit)},
            }
        })
        .to_string(),
    )?;
    assert_eq!(build_versions_with_options(&fx.index, &spec, &mut_fk_opts(None))?.status, VersionsStatus::Ok);

    let reader = fx.open()?;
    let (users_r, orders_r) = (reader.table("users").unwrap(), reader.table("orders").unwrap());
    let (u1, u2, u3) = (node_i64(&users_r, 1)?, node_i64(&users_r, 2)?, node_i64(&users_r, 3)?);
    let (o100, o101) = (node_i64(&orders_r, 100)?, node_i64(&orders_r, 101)?);

    assert!(reader.edge_versions("orders_seller_id_to_users_id").is_none());
    assert!(reader.edge_versions("orders_seller_id_to_users_id_reverse").is_none());

    let (buyer_fwd, buyer_rev) = ("orders_buyer_id_to_users_id", "orders_buyer_id_to_users_id_reverse");
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o100, 79)?, Some(Some((u1, 0))));
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o100, 80)?, Some(Some((u2, 0))));
    assert_eq!(forward_override(&reader, buyer_fwd, &orders_r, o101, 80)?, None);
    assert_rev_unordered(&reader, buyer_rev, &users_r, u1, 79, &[(o100, 0), (o101, 0)])?;
    assert_rev_unordered(&reader, buyer_rev, &users_r, u1, 80, &[(o101, 0)])?;

    let (mgr_fwd, mgr_rev) = ("users_manager_id_to_users_id", "users_manager_id_to_users_id_reverse");
    assert_eq!(forward_override(&reader, mgr_fwd, &users_r, u1, 49)?, Some(Some((u1, 0))));
    assert_eq!(forward_override(&reader, mgr_fwd, &users_r, u1, 50)?, Some(Some((u2, 0))));
    assert_rev_unordered(&reader, mgr_rev, &users_r, u1, 49, &[(u1, 0)])?;
    assert_rev_unordered(&reader, mgr_rev, &users_r, u1, 50, &[])?;
    assert_rev_unordered(&reader, mgr_rev, &users_r, u2, 49, &[(u3, 0)])?;
    assert_rev_unordered(&reader, mgr_rev, &users_r, u2, 50, &[(u1, 0), (u3, 0)])?;
    Ok(())
}

#[test]
fn forward_and_reverse_dest_sort_keys_match_base_csr_and_order_correctly() -> Result<()> {
    let fx = Fixture::new(vec![
        (
            table_spec("groups", "id", Some("created_at"), &[("id", "int64"), ("created_at", "timestamp")], vec![]),
            vec![("id", i64s(&[Some(10), Some(20)])), ("created_at", ts_secs(&[1_000, 2_000]))],
        ),
        (
            table_spec(
                "members",
                "id",
                Some("joined_at"),
                &[("id", "int64"), ("group_id", "int64"), ("joined_at", "timestamp")],
                vec![json!({
                    "src_column": "group_id",
                    "dst_table": "groups",
                    "bidirectional": true,
                    "forward": {"time": {"table": "groups", "column": "created_at", "unit": "s"}},
                    "reverse": {"time": {"table": "members", "column": "joined_at", "unit": "s"}},
                })],
            ),
            vec![
                ("id", i64s(&[Some(1), Some(2), Some(3)])),
                ("group_id", i64s(&[Some(20), Some(20), Some(10)])),
                ("joined_at", ts_secs(&[300, 500, 100])),
            ],
        ),
    ])?;
    fx.build_i64("members", &[(1, "group_id", Some("10"), Some("20"), 600_000)], &mut_fk_opts(None))?;

    {
        let reader = fx.open()?;
        let (members_r, groups_r) = (reader.table("members").unwrap(), reader.table("groups").unwrap());
        assert!(reader.edge_versions(FWD_REL).unwrap().has_sort_key());
        assert!(reader.edge_versions(REV_REL).unwrap().has_sort_key());

        let (m1, m2, m3) = (node_i64(&members_r, 1)?, node_i64(&members_r, 2)?, node_i64(&members_r, 3)?);
        let (g10, g20) = (node_i64(&groups_r, 10)?, node_i64(&groups_r, 20)?);

        let g10_sk = base_csr_edges(&members_r, m3, FWD_REL)?[0].1;
        let g20_sk = base_csr_edges(&members_r, m2, FWD_REL)?[0].1;
        assert_ne!(g10_sk, g20_sk);
        assert_eq!(forward_override(&reader, FWD_REL, &members_r, m1, 599)?, Some(Some((g10, g10_sk))));
        assert_eq!(forward_override(&reader, FWD_REL, &members_r, m1, 600)?, Some(Some((g20, g20_sk))));

        let base_g20_rev = base_csr_edges(&groups_r, g20, REV_REL)?;
        let m2_sk = base_g20_rev.iter().find(|&&(s, _)| s == m2).unwrap().1;
        let m1_sk = base_g20_rev.iter().find(|&&(s, _)| s == m1).unwrap().1;
        let m3_sk = base_csr_edges(&groups_r, g10, REV_REL)?.iter().find(|&&(s, _)| s == m3).unwrap().1;

        let rev_meta = reader.metadata().edge_relations.iter().find(|r| r.name == REV_REL).unwrap();
        let rev_dec = SortKeyDecoder::new(rev_meta.dest_sort_key.as_ref().unwrap());
        for &(dst, tau, want) in &[
            (g10, 599, &[(m1, m1_sk), (m3, m3_sk)][..]),
            (g20, 599, &[(m2, m2_sk)]),
            (g10, 600, &[(m3, m3_sk)]),
            (g20, 600, &[(m2, m2_sk), (m1, m1_sk)]),
            (g20, 400, &[]),
        ] {
            assert_eq!(reverse_edges_at(&reader, REV_REL, &groups_r, dst, tau, Some(&rev_dec))?, Some(want.to_vec()));
        }
    }

    // Mutating sort key column itself must still be refused
    let err = fx
        .build_i64("members", &[(1, "joined_at", Some("250"), Some("300"), 600_000)], &mut_fk_opts(None))
        .err()
        .ok_or_else(|| anyhow!("expected sort key mutation to be refused"))?;
    let report = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(report.status, VersionsStatus::Refused);
    assert!(report.refusals.contains_key(reasons::CREATE_TIME) || report.refusals.contains_key(reasons::EDGE_SORT_KEY));
    Ok(())
}

#[test]
fn orphan_historical_fk_target_maps_to_no_edge() -> Result<()> {
    let fx = groups_and_members_fixture(true)?;
    fx.build_i64("members", &[(1, "group_id", Some("999"), Some("10"), 200_000)], &mut_fk_opts(None))?;

    let reader = fx.open()?;
    let (members, groups) = (reader.table("members").unwrap(), reader.table("groups").unwrap());
    let (m1, m3, g10) = (node_i64(&members, 1)?, node_i64(&members, 3)?, node_i64(&groups, 10)?);

    assert_eq!(forward_override(&reader, FWD_REL, &members, m1, 199)?, Some(None));
    assert_eq!(forward_override(&reader, FWD_REL, &members, m1, 200)?, Some(Some((g10, 0))));
    assert_rev_unordered(&reader, REV_REL, &groups, g10, 199, &[(m3, 0)])?;
    assert_rev_unordered(&reader, REV_REL, &groups, g10, 200, &[(m1, 0), (m3, 0)])?;
    Ok(())
}

#[test]
fn negative_int64_and_string_primary_keys_resolve_accurately() -> Result<()> {
    let fx_neg = Fixture::new(vec![
        (
            table_spec("neg_groups", "id", None, &[("id", "int64")], vec![]),
            vec![("id", i64s(&[Some(-100), Some(-50), Some(-1)]))],
        ),
        (
            table_spec(
                "neg_members",
                "id",
                Some("ts"),
                &[("id", "int64"), ("group_id", "int64"), ("ts", "timestamp")],
                vec![json!({"src_column": "group_id", "dst_table": "neg_groups", "bidirectional": true})],
            ),
            vec![
                ("id", i64s(&[Some(-10), Some(-20)])),
                ("group_id", i64s(&[Some(-50), Some(-100)])),
                ("ts", ts_secs(&[1, 1])),
            ],
        ),
    ])?;
    fx_neg.build_i64(
        "neg_members",
        &[
            (-10, "group_id", Some("-100"), Some("-1"), 100_000),
            (-10, "group_id", Some("-1"), Some("-50"), 200_000),
        ],
        &mut_fk_opts(None),
    )?;
    let r = fx_neg.open()?;
    let (m_r, g_r) = (r.table("neg_members").unwrap(), r.table("neg_groups").unwrap());
    let (fwd, rev) = ("neg_members_group_id_to_neg_groups_id", "neg_members_group_id_to_neg_groups_id_reverse");
    let (m10, m20) = (node_i64(&m_r, -10)?, node_i64(&m_r, -20)?);
    let (g100, g50, g1) = (node_i64(&g_r, -100)?, node_i64(&g_r, -50)?, node_i64(&g_r, -1)?);

    assert_eq!(forward_override(&r, fwd, &m_r, m10, 50)?, Some(Some((g100, 0))));
    assert_eq!(forward_override(&r, fwd, &m_r, m10, 150)?, Some(Some((g1, 0))));
    assert_eq!(forward_override(&r, fwd, &m_r, m10, 250)?, Some(Some((g50, 0))));
    assert_rev_unordered(&r, rev, &g_r, g100, 50, &[(m10, 0), (m20, 0)])?;
    assert_rev_unordered(&r, rev, &g_r, g100, 150, &[(m20, 0)])?;
    assert_rev_unordered(&r, rev, &g_r, g1, 150, &[(m10, 0)])?;
    assert_rev_unordered(&r, rev, &g_r, g50, 250, &[(m10, 0)])?;

    let fx_str = Fixture::new(vec![
        (
            table_spec("str_groups", "code", None, &[("code", "string")], vec![]),
            vec![("code", strs(&[Some("grp-alpha"), Some("grp-beta")]))],
        ),
        (
            table_spec(
                "str_members",
                "uid",
                Some("ts"),
                &[("uid", "string"), ("group_code", "string"), ("ts", "timestamp")],
                vec![json!({"src_column": "group_code", "dst_table": "str_groups", "bidirectional": true})],
            ),
            vec![
                ("uid", strs(&[Some("u-1"), Some("u-2")])),
                ("group_code", strs(&[Some("grp-beta"), Some("grp-alpha")])),
                ("ts", ts_secs(&[1, 1])),
            ],
        ),
    ])?;
    fx_str.build_str(
        "str_members",
        &[("u-1", "group_code", Some("grp-alpha"), Some("grp-beta"), 300_000)],
        &mut_fk_opts(None),
    )?;
    let rs = fx_str.open()?;
    let (sm_r, sg_r) = (rs.table("str_members").unwrap(), rs.table("str_groups").unwrap());
    let (sfwd, srev) = ("str_members_group_code_to_str_groups_code", "str_members_group_code_to_str_groups_code_reverse");
    let (u1, u2) = (node_str(&sm_r, "u-1")?, node_str(&sm_r, "u-2")?);
    let (ga, gb) = (node_str(&sg_r, "grp-alpha")?, node_str(&sg_r, "grp-beta")?);

    assert_eq!(forward_override(&rs, sfwd, &sm_r, u1, 299)?, Some(Some((ga, 0))));
    assert_eq!(forward_override(&rs, sfwd, &sm_r, u1, 300)?, Some(Some((gb, 0))));
    assert_eq!(forward_override(&rs, sfwd, &sm_r, u2, 300)?, None);
    assert_rev_unordered(&rs, srev, &sg_r, ga, 299, &[(u1, 0), (u2, 0)])?;
    assert_rev_unordered(&rs, srev, &sg_r, ga, 300, &[(u2, 0)])?;
    assert_rev_unordered(&rs, srev, &sg_r, gb, 299, &[])?;
    assert_rev_unordered(&rs, srev, &sg_r, gb, 300, &[(u1, 0)])?;
    Ok(())
}

#[test]
fn forced_lz4_spill_matches_unspilled_bit_exact_and_rolls_back_on_refusal() -> Result<()> {
    let (n_groups, n_tickets) = (40i64, 400i64);
    let final_notes: Vec<String> = (1..=n_tickets)
        .map(|t| format!("final-note-{t:04}-{}", "Z".repeat(480)))
        .collect();
    let final_tiers: Vec<String> = (1..=n_tickets).map(|t| format!("tier-{}", t % 5)).collect();
    let final_groups: Vec<Option<i64>> = (1..=n_tickets)
        .map(|t| (t % 17 != 0).then_some(((t * 7) % n_groups) + 1))
        .collect();

    let mut tickets_spec = table_spec(
        "tickets",
        "id",
        Some("created_at"),
        &[("id", "int64"), ("group_id", "int64"), ("tier", "string"), ("notes", "string"), ("created_at", "timestamp")],
        vec![json!({"src_column": "group_id", "dst_table": "groups", "bidirectional": true})],
    );
    tickets_spec["columns"][2]["semantic_type"] = json!("categorical");

    let fx = Fixture::new_with_opts(
        vec![
            (
                table_spec("groups", "id", None, &[("id", "int64"), ("name", "string")], vec![]),
                vec![
                    ("id", i64s(&(1..=n_groups).map(Some).collect::<Vec<_>>())),
                    ("name", Arc::new(StringArray::from_iter_values((1..=n_groups).map(|g| format!("group-{g}"))))),
                ],
            ),
            (
                tickets_spec,
                vec![
                    ("id", i64s(&(1..=n_tickets).map(Some).collect::<Vec<_>>())),
                    ("group_id", i64s(&final_groups)),
                    ("tier", Arc::new(StringArray::from_iter_values(final_tiers.iter().map(String::as_str)))),
                    ("notes", Arc::new(StringArray::from_iter_values(final_notes.iter().map(String::as_str)))),
                    ("created_at", ts_secs(&vec![10; n_tickets as usize])),
                ],
            ),
        ],
        4,
        IngestOptions { col_stats: true, ..IngestOptions::default() },
    )?;

    // >3.5 MiB audit payload across 4 shards forces multi-bucket spill at mem_budget_mb=1
    type OwnedChange = (i64, &'static str, Option<String>, Option<String>, i64);
    let mut rows: Vec<OwnedChange> = Vec::new();
    for t in 1..=n_tickets {
        let g0 = Some((t % n_groups) + 1);
        let g1 = (t % 11 != 0).then_some(((t * 3) % n_groups) + 1);
        let g2 = final_groups[(t - 1) as usize];
        rows.push((t, "group_id", g0.map(|v| v.to_string()), g1.map(|v| v.to_string()), 100_000));
        rows.push((t, "group_id", g1.map(|v| v.to_string()), g2.map(|v| v.to_string()), 200_000));
        rows.push((t, "tier", Some(format!("hist-tier-{}", t % 7)), Some(format!("mid-tier-{}", t % 6)), 100_000));
        rows.push((t, "tier", Some(format!("mid-tier-{}", t % 6)), Some(final_tiers[(t - 1) as usize].clone()), 200_000));

        let mut prev = format!("init-note-{t:04}-{}", "A".repeat(480));
        for step in 1..=4 {
            let next = if step == 4 {
                final_notes[(t - 1) as usize].clone()
            } else {
                format!("step{step}-note-{t:04}-{}", ["B", "C", "D"][(step - 1) as usize].repeat(480))
            };
            rows.push((t, "notes", Some(prev), Some(next.clone()), (50 + step * 50) * 1_000));
            prev = next;
        }
    }

    let write_chunked = |path: &Path, rows: &[OwnedChange]| -> Result<()> {
        let mut writer: Option<ArrowWriter<fs::File>> = None;
        for chunk in rows.chunks(512) {
            let changes: Vec<Change> = chunk.iter().map(|r| (r.0, r.1, r.2.as_deref(), r.3.as_deref(), r.4)).collect();
            let cols = audit_columns_i64(&changes).into_iter().map(|(n, a)| (n, a, true));
            let batch = RecordBatch::try_from_iter_with_nullable(cols)?;
            let w = match writer.as_mut() {
                Some(w) => w,
                None => writer.insert(ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?),
            };
            w.write(&batch)?;
        }
        if let Some(w) = writer {
            w.close()?;
        }
        Ok(())
    };

    let audit_path = fx.dir.path().join("audit.parquet");
    write_chunked(&audit_path, &rows)?;

    let unspilled_report = fx.build_from_parquet("tickets", &audit_path, &mut_fk_opts(None))?;
    assert_eq!(unspilled_report.status, VersionsStatus::Ok);
    assert_no_temp_entries(&fx.index)?;
    verify_snapshot_integrity(&fx.index)?;
    let unspilled_tree = collect_files(&fx.index.join("versions"), &|_| true)?;
    let unspilled_stats = fs::read(fx.index.join("col_stats.json"))?;
    assert!(unspilled_tree.keys().any(|p| p.starts_with("_edges") && p.ends_with("manifest.json")));

    let assert_intact = || -> Result<()> {
        assert_no_temp_entries(&fx.index)?;
        verify_snapshot_integrity(&fx.index)?;
        assert_eq!(collect_files(&fx.index.join("versions"), &|_| true)?, unspilled_tree);
        assert_eq!(fs::read(fx.index.join("col_stats.json"))?, unspilled_stats);
        Ok(())
    };

    let spilled_report = fx.build_from_parquet("tickets", &audit_path, &mut_fk_opts(Some(1)))?;
    assert_eq!(spilled_report, unspilled_report);
    assert_intact()?;

    // Refusal rollback under forced spill leaves existing versions/ and col_stats.json intact
    rows.last_mut().unwrap().3 = Some(format!("wrong-final-note-{}", "X".repeat(480)));
    let bad_path = fx.dir.path().join("bad_audit.parquet");
    write_chunked(&bad_path, &rows)?;
    let err = fx
        .build_from_parquet("tickets", &bad_path, &mut_fk_opts(Some(1)))
        .expect_err("corrupted final value must refuse");
    let gate_report = err.downcast::<VersionsGateError>()?.0;
    assert_eq!(gate_report.status, VersionsStatus::Refused);
    assert!(gate_report.refusals.contains_key(reasons::LAST_VALUE_MISMATCH));
    assert_intact()?;
    Ok(())
}
