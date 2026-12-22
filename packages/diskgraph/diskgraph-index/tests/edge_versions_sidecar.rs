// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_core::metadata::{
    DatasetMetadata, EdgeSortKeyMetadata, EdgeSortKeyTimestampEncoding, EdgeSortKeyTimestampKind,
    EdgeSortKeyTimestampMetadata, EdgeSortKeyWeightEncoding, EdgeSortKeyWeightKind,
    EdgeSortKeyWeightMetadata,
};
use diskgraph_core::sortkey::{ordered_signed_to_u64, SortKeyDecoder};
use diskgraph_core::time::TimeUnit;
use diskgraph_index::edge_versions::{
    relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersions,
    EdgeVersionsManifest, ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta,
    ReverseEdgeEntry, ReverseEdgeInterval, ReverseShardWriter, ShardEdgeVersions,
    ShardEdgeVersionsMeta, EDGE_VERSIONS_DIR, EDGE_VERSIONS_FORMAT_VERSION, NULL_DST,
    REV_BLOCK_SIZE,
};
use diskgraph_index::graph::{GraphDataSource, GraphIndexBuilder, GraphIndexReader};
use diskgraph_index::versions::{
    write_versions_with_staging, EntryBatch, ShardVersionsInput, TableVersions, TableVersionsInput,
    VERSIONS_DIR,
};
use diskgraph_rowpack::{
    CellRef, ColumnContext, ColumnEncoding, IngestedType, RowPackContext, RowPackDecoder,
    RowPackEncoder, RowPackScratch, StringEncoding, ValueRef,
};
use serde_json::json;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};
use std::fs;

const BUILD: &str = "build-edges-1";
const FWD_REL: &str = "Orders_user_id_Users";
const REV_REL: &str = "Users_rev_Orders_user_id";

fn make_sort_key_meta(anchor: i64, step: i64) -> EdgeSortKeyMetadata {
    EdgeSortKeyMetadata {
        width_bits: 64,
        timestamp: Some(EdgeSortKeyTimestampMetadata {
            table: "Orders".into(),
            column: "created_at".into(),
            encoding: EdgeSortKeyTimestampEncoding {
                kind: EdgeSortKeyTimestampKind::Int32,
                anchor,
                step,
            },
        }),
        weight: Some(EdgeSortKeyWeightMetadata {
            table: "Orders".into(),
            expr: "w".into(),
            encoding: EdgeSortKeyWeightEncoding {
                dtype: EdgeSortKeyWeightKind::UInt32,
            },
        }),
    }
}

fn encode_ts_weight_key(anchor: i64, step: i64, ts: Option<i64>, weight: u32) -> u64 {
    let delta = ts.map_or(i32::MIN as i64, |t| (t - anchor) / step);
    (ordered_signed_to_u64(delta, 32) << 32) | u64::from(weight)
}

fn fwd_entry(local: u64, steps: &[(i64, u64, u64)], has_sk: bool) -> ForwardEdgeEntry {
    ForwardEdgeEntry {
        local,
        times: steps.iter().map(|&(t, _, _)| t).collect(),
        dsts: steps.iter().map(|&(_, d, _)| d).collect(),
        sort_keys: if has_sk {
            steps.iter().map(|&(_, _, s)| s).collect()
        } else {
            Vec::new()
        },
    }
}

fn rev_iv(src_id: u64, t_start: i64, t_end: i64, sort_key: u64) -> ReverseEdgeInterval {
    ReverseEdgeInterval {
        src_id,
        t_start,
        t_end,
        sort_key,
    }
}

fn rel_meta(
    direction: EdgeVersionDirection,
    src_type: &str,
    dst_type: &str,
    has_sort_key: bool,
    shards: Vec<ShardEdgeVersionsMeta>,
) -> RelationEdgeVersionsMeta {
    RelationEdgeVersionsMeta {
        direction,
        src_type: src_type.into(),
        dst_type: dst_type.into(),
        has_sort_key,
        shards,
    }
}

fn collect_reverse(
    reader: &ShardEdgeVersions,
    local: u64,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
    limit: Option<usize>,
) -> Result<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    reader.reverse_visit_at(local, tau, decoder, limit, |src_id, sk| {
        out.push((src_id, sk));
        Ok(true)
    })?;
    Ok(out)
}

fn make_metadata(
    build: Option<&str>,
    clock: &str,
    orders_shards: &[u64],
    users_shards: &[u64],
    fwd_has_sk: bool,
    rev_has_sk: bool,
    with_edge_shards: bool,
) -> DatasetMetadata {
    let build_shards = |counts: &[u64]| -> (u64, Vec<serde_json::Value>) {
        let mut next = 0u64;
        let shards = counts
            .iter()
            .map(|&n| {
                let min_id = next;
                next += n;
                json!({"min_id": min_id, "max_id": next - 1})
            })
            .collect();
        (next - 1, shards)
    };
    let (orders_max, orders_s) = build_shards(orders_shards);
    let (users_max, users_s) = build_shards(users_shards);
    let fwd_shards = if with_edge_shards {
        json!([{"path": "fwd", "src_min_id": 0, "src_max_id": orders_max}])
    } else {
        json!([])
    };
    let rev_shards = if with_edge_shards {
        json!([{"path": "rev", "src_min_id": 0, "src_max_id": users_max}])
    } else {
        json!([])
    };
    serde_json::from_value(json!({
        "dataset_name": "edge_versions_test",
        "index_build_id": build,
        "timestamp_unit": clock,
        "node_types": [
            {"name": "Orders", "max_id": orders_max, "shards": orders_s},
            {"name": "Users", "max_id": users_max, "shards": users_s}
        ],
        "edge_relations": [
            {
                "name": FWD_REL,
                "src_type": "Orders",
                "dst_type": "Users",
                "shards": fwd_shards,
                "dest_sort_key_bits": if fwd_has_sk { json!(64) } else { json!(null) }
            },
            {
                "name": REV_REL,
                "src_type": "Users",
                "dst_type": "Orders",
                "shards": rev_shards,
                "dest_sort_key_bits": if rev_has_sk { json!(64) } else { json!(null) },
                "reverse_of": if with_edge_shards { json!(FWD_REL) } else { json!(null) }
            }
        ]
    }))
    .unwrap()
}

fn brute_force_reverse(
    open: &[ReverseEdgeInterval],
    closed: &[ReverseEdgeInterval],
    has_sort_key: bool,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
) -> Vec<(u64, u64)> {
    let sk_ok = |e: &ReverseEdgeInterval| {
        !has_sort_key
            || decoder
                .and_then(|d| d.decode(e.sort_key).0)
                .map_or(true, |ts| ts <= tau)
    };
    let mut live: Vec<ReverseEdgeInterval> = open
        .iter()
        .copied()
        .filter(|e| e.t_start <= tau && sk_ok(e))
        .chain(
            closed
                .iter()
                .copied()
                .filter(|e| e.t_start <= tau && tau < e.t_end && sk_ok(e)),
        )
        .collect();
    if has_sort_key {
        live.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
    } else {
        live.sort_by_key(|e| (Reverse(e.t_start), e.src_id));
    }
    live.into_iter()
        .map(|e| (e.src_id, if has_sort_key { e.sort_key } else { 0 }))
        .collect()
}

#[test]
fn forward_round_trip_and_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let edges_root = dir.path().join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);

    for has_sk in [false, true] {
        let shard_dir = relation_shard_dir(&edges_root, FWD_REL, 0);
        let _ = fs::remove_dir_all(&shard_dir);
        let mut writer = ForwardShardWriter::create(&shard_dir, 0, 140, has_sk).unwrap();

        // Word-boundary locals: 0, 3, 63, 64, 128
        let entries = [
            fwd_entry(0, &[(i64::MIN, 42, 700)], has_sk),
            fwd_entry(3, &[(100, 10, 111), (200, 20, 222), (350, 30, 333)], has_sk),
            fwd_entry(
                63,
                &[(10, NULL_DST, 0), (50, 77, 500), (100, NULL_DST, 0), (200, 88, 900)],
                has_sk,
            ),
            fwd_entry(64, &[(i64::MIN, NULL_DST, 0), (500, 99, 999)], has_sk),
            fwd_entry(128, &[(1000, 1234, 4321)], has_sk),
        ];
        for e in &entries {
            writer.push(e).unwrap();
        }
        let meta = writer.finish().unwrap();
        assert_eq!((meta.shard, meta.nodes, meta.active_nodes, meta.entries), (0, 140, 5, 11));

        let reader =
            ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Forward, has_sk)
                .unwrap();
        assert_eq!(reader.direction(), EdgeVersionDirection::Forward);
        assert_eq!(reader.has_sort_key(), has_sk);
        let sk = |v: u64| if has_sk { v } else { 0 };

        for local in 0..140u64 {
            assert_eq!(reader.contains(local).unwrap(), matches!(local, 0 | 3 | 63 | 64 | 128));
        }

        // Active nodes: verify forward_at and forward_override_at (Some(None) vs None)
        let cases = [
            (0u64, i64::MIN, Some((42u64, sk(700)))),
            (0, 0, Some((42, sk(700)))),
            (0, i64::MAX, Some((42, sk(700)))),
            (3, i64::MIN, None),
            (3, 99, None),
            (3, 100, Some((10, sk(111)))),
            (3, 199, Some((10, sk(111)))),
            (3, 200, Some((20, sk(222)))),
            (3, 349, Some((20, sk(222)))),
            (3, 350, Some((30, sk(333)))),
            (3, i64::MAX, Some((30, sk(333)))),
            (63, 9, None),
            (63, 10, None),
            (63, 49, None),
            (63, 50, Some((77, sk(500)))),
            (63, 99, Some((77, sk(500)))),
            (63, 100, None),
            (63, 199, None),
            (63, 200, Some((88, sk(900)))),
            (63, i64::MAX, Some((88, sk(900)))),
            (64, i64::MIN, None),
            (64, 499, None),
            (64, 500, Some((99, sk(999)))),
            (128, 999, None),
            (128, 1000, Some((1234, sk(4321)))),
        ];
        for &(local, tau, expected) in &cases {
            assert_eq!(reader.forward_at(local, tau).unwrap(), expected);
            assert_eq!(reader.forward_override_at(local, tau).unwrap(), Some(expected));
        }

        for inactive in [1, 2, 4, 62, 65, 127, 129, 139] {
            for tau in [i64::MIN, 0, 500, i64::MAX] {
                assert_eq!(reader.forward_at(inactive, tau).unwrap(), None);
                assert_eq!(reader.forward_override_at(inactive, tau).unwrap(), None);
            }
        }

        assert!(reader.forward_at(140, 0).is_err());
        assert!(reader.forward_override_at(140, 0).is_err());
        assert!(reader.contains(140).is_err());
        assert!(collect_reverse(&reader, 0, 0, None, None).is_err());
    }
}

#[test]
fn reverse_round_trip_no_sort_key_many_blocks_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let shard_dir = dir.path().join("rev_no_sk");

    let mut closed: Vec<_> = (0..260usize)
        .map(|i| {
            let (t_start, t_end) = match i / REV_BLOCK_SIZE {
                0 => (900 - i as i64, 950 - i as i64 / 2),
                1 => (600 - (i - 64) as i64, 640 - (i - 64) as i64 / 3),
                2 => (400 - (i - 128) as i64, 700),
                3 => (200 - (i - 192) as i64, 220 - (i - 192) as i64 / 4),
                _ => (50 - (i - 256) as i64, 80),
            };
            rev_iv(1000 + i as u64, t_start, t_end, 0)
        })
        .collect();
    closed.push(rev_iv(50, 500, 650, 0));
    closed.push(rev_iv(2500, 500, 650, 0));
    closed.sort_by_key(|e| (Reverse(e.t_start), e.src_id));

    let mut open = vec![
        rev_iv(1, 920, i64::MAX, 0),
        rev_iv(2, 620, i64::MAX, 0),
        rev_iv(100, 500, i64::MAX, 0),
        rev_iv(3, 180, i64::MAX, 0),
        rev_iv(4, i64::MIN, i64::MAX, 0),
    ];
    open.sort_by_key(|e| (Reverse(e.t_start), e.src_id));

    let mut writer = ReverseShardWriter::create(&shard_dir, 0, 130, false).unwrap();
    writer
        .push(&ReverseEdgeEntry {
            local: 5,
            open: open.clone(),
            closed: closed.clone(),
        })
        .unwrap();
    for local in [63u64, 64, 129] {
        writer
            .push(&ReverseEdgeEntry {
                local,
                open: vec![rev_iv(local + 10, 100, i64::MAX, 0)],
                closed: vec![],
            })
            .unwrap();
    }
    let meta = writer.finish().unwrap();
    assert_eq!(meta.active_nodes, 4);
    assert_eq!(meta.entries, (open.len() + closed.len() + 3) as u64);

    let reader =
        ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Reverse, false).unwrap();
    assert_eq!(reader.direction(), EdgeVersionDirection::Reverse);
    assert!(!reader.has_sort_key());
    assert!(reader.forward_at(5, 0).is_err());
    assert!(reader.forward_override_at(5, 0).is_err());
    assert!(reader.contains(130).is_err());
    for local in 0..130u64 {
        assert_eq!(reader.contains(local).unwrap(), matches!(local, 5 | 63 | 64 | 129));
    }

    for tau in (0..=1000).chain([i64::MIN, i64::MAX]) {
        assert_eq!(
            collect_reverse(&reader, 5, tau, None, None).unwrap(),
            brute_force_reverse(&open, &closed, false, tau, None),
            "tau={tau}"
        );
    }

    // Callback rejection (Ok(false)) must not count toward limit
    let tau = 550;
    let all = brute_force_reverse(&open, &closed, false, tau, None);
    assert!(all.len() > 20);
    let mut accepted = Vec::new();
    reader
        .reverse_visit_at(5, tau, None, Some(7), |src_id, sk| {
            if src_id % 2 == 0 {
                accepted.push((src_id, sk));
                Ok(true)
            } else {
                Ok(false)
            }
        })
        .unwrap();
    let want: Vec<_> = all.iter().copied().filter(|(s, _)| s % 2 == 0).take(7).collect();
    assert_eq!(accepted, want);
    assert!(collect_reverse(&reader, 5, tau, None, Some(0)).unwrap().is_empty());
    assert!(collect_reverse(&reader, 6, tau, None, None).unwrap().is_empty());
}

#[test]
fn reverse_round_trip_with_sort_key_and_decoder_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let shard_dir = dir.path().join("rev_with_sk");
    let sk_meta = make_sort_key_meta(0, 1);
    let decoder = SortKeyDecoder::new(&sk_meta);

    let mut closed: Vec<_> = (0..240usize)
        .map(|i| {
            let sk = encode_ts_weight_key(0, 1, Some(1000 - i as i64 * 3), i as u32 % 7);
            let (t_start, t_end) = match i / REV_BLOCK_SIZE {
                0 => (800 - i as i64 % 20, 880),
                1 => (500 + (i - 64) as i64 % 30, 560),
                2 => (200 + (i - 128) as i64 % 40, 750),
                _ => (50 + (i - 192) as i64 % 20, 120),
            };
            rev_iv(5000 + i as u64, t_start, t_end, sk)
        })
        .collect();
    for j in 0..10u64 {
        let sk = encode_ts_weight_key(0, 1, None, 100 + j as u32);
        closed.push(rev_iv(9000 + j, 100 + j as i64 * 20, 400 + j as i64 * 20, sk));
    }
    let tie_sk = encode_ts_weight_key(0, 1, Some(600), 5);
    closed.push(rev_iv(40, 300, 700, tie_sk));
    closed.push(rev_iv(80, 300, 700, tie_sk));
    closed.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));

    let mut open = vec![
        rev_iv(60, 300, i64::MAX, tie_sk),
        rev_iv(99, 350, i64::MAX, tie_sk),
        rev_iv(11, 100, i64::MAX, encode_ts_weight_key(0, 1, Some(900), 1)),
        rev_iv(12, 700, i64::MAX, encode_ts_weight_key(0, 1, Some(200), 1)),
        rev_iv(13, 50, i64::MAX, encode_ts_weight_key(0, 1, None, 50)),
    ];
    open.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));

    let mut writer = ReverseShardWriter::create(&shard_dir, 0, 10, true).unwrap();
    writer
        .push(&ReverseEdgeEntry {
            local: 2,
            open: open.clone(),
            closed: closed.clone(),
        })
        .unwrap();
    let meta = writer.finish().unwrap();
    let reader =
        ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Reverse, true).unwrap();
    assert!(reader.has_sort_key());

    for tau in (0..=1100).chain([i64::MIN, i64::MAX]) {
        assert_eq!(
            collect_reverse(&reader, 2, tau, Some(&decoder), None).unwrap(),
            brute_force_reverse(&open, &closed, true, tau, Some(&decoder)),
            "decoder tau={tau}"
        );
        if tau % 17 == 0 || tau == i64::MIN || tau == i64::MAX {
            assert_eq!(
                collect_reverse(&reader, 2, tau, None, None).unwrap(),
                brute_force_reverse(&open, &closed, true, tau, None),
                "no-decoder tau={tau}"
            );
        }
    }

    let tie_ids: Vec<_> = collect_reverse(&reader, 2, 650, Some(&decoder), None)
        .unwrap()
        .into_iter()
        .filter_map(|(src, sk)| (sk == tie_sk).then_some(src))
        .collect();
    assert_eq!(tie_ids, vec![99, 40, 60, 80]);
}

#[test]
fn writers_reject_invalid_inputs() {
    let dir = tempfile::tempdir().unwrap();

    let mut fw = ForwardShardWriter::create(&dir.path().join("fwd_bad"), 0, 10, true).unwrap();
    fw.push(&fwd_entry(3, &[(10, 1, 100), (20, 2, 200)], true))
        .unwrap();
    let bad_fwd = [
        fwd_entry(3, &[(10, 1, 100)], true),
        fwd_entry(2, &[(10, 1, 100)], true),
        fwd_entry(10, &[(10, 1, 100)], true),
        fwd_entry(4, &[], true),
        ForwardEdgeEntry { local: 4, times: vec![10, 20], dsts: vec![1], sort_keys: vec![100, 200] },
        ForwardEdgeEntry { local: 4, times: vec![10, 20], dsts: vec![1, 2], sort_keys: vec![100] },
        fwd_entry(4, &[(20, 1, 100), (20, 2, 200)], true),
        fwd_entry(4, &[(30, 1, 100), (20, 2, 200)], true),
    ];
    for entry in &bad_fwd {
        assert!(fw.push(entry).is_err());
    }

    let mut fw_no_sk =
        ForwardShardWriter::create(&dir.path().join("fwd_no_sk"), 0, 10, false).unwrap();
    assert!(fw_no_sk.push(&fwd_entry(0, &[(10, 1, 99)], true)).is_err());

    let mut rw = ReverseShardWriter::create(&dir.path().join("rev_bad"), 0, 10, true).unwrap();
    let bad_rev = [
        ReverseEdgeEntry { local: 0, open: vec![], closed: vec![] },
        ReverseEdgeEntry { local: 0, open: vec![rev_iv(1, 10, 20, 1)], closed: vec![] },
        ReverseEdgeEntry { local: 0, open: vec![], closed: vec![rev_iv(1, 10, i64::MAX, 1)] },
        ReverseEdgeEntry { local: 0, open: vec![], closed: vec![rev_iv(1, 20, 20, 1)] },
        ReverseEdgeEntry {
            local: 0,
            open: vec![rev_iv(1, 10, i64::MAX, 10), rev_iv(2, 10, i64::MAX, 20)],
            closed: vec![],
        },
        ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![rev_iv(5, 10, 20, 10), rev_iv(2, 10, 20, 10)],
        },
    ];
    for entry in &bad_rev {
        assert!(rw.push(entry).is_err());
    }
}

#[test]
fn manifest_validation_rejects_mismatches() {
    let dir = tempfile::tempdir().unwrap();
    let meta_ok = make_metadata(Some(BUILD), "seconds", &[10], &[8], false, true, false);
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok).unwrap().is_empty());

    let edges_root = dir.path().join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);
    let fwd_dir = relation_shard_dir(&edges_root, FWD_REL, 0);
    let mut fw = ForwardShardWriter::create(&fwd_dir, 0, 10, false).unwrap();
    fw.push(&fwd_entry(1, &[(100, 3, 0)], false)).unwrap();
    let fwd_shard_meta = fw.finish().unwrap();

    let rev_dir = relation_shard_dir(&edges_root, REV_REL, 0);
    let mut rw = ReverseShardWriter::create(&rev_dir, 0, 8, true).unwrap();
    rw.push(&ReverseEdgeEntry {
        local: 3,
        open: vec![rev_iv(1, 100, i64::MAX, 55)],
        closed: vec![],
    })
    .unwrap();
    let rev_shard_meta = rw.finish().unwrap();

    let valid_manifest = EdgeVersionsManifest {
        format_version: EDGE_VERSIONS_FORMAT_VERSION,
        base_index_build_id: BUILD.into(),
        timestamp_unit: TimeUnit::Seconds,
        relations: BTreeMap::from([
            (FWD_REL.into(), rel_meta(EdgeVersionDirection::Forward, "Orders", "Users", false, vec![fwd_shard_meta])),
            (REV_REL.into(), rel_meta(EdgeVersionDirection::Reverse, "Users", "Orders", true, vec![rev_shard_meta])),
        ]),
    };
    write_edge_manifest(&edges_root, &valid_manifest).unwrap();

    let loaded = EdgeVersions::load_all(dir.path(), &meta_ok).unwrap();
    assert_eq!(loaded.len(), 2);
    let fwd_ev = &loaded[FWD_REL];
    assert_eq!((fwd_ev.src_type(), fwd_ev.dst_type(), fwd_ev.direction(), fwd_ev.has_sort_key()), ("Orders", "Users", EdgeVersionDirection::Forward, false));
    assert_eq!(fwd_ev.shard(0).unwrap().forward_at(1, 100).unwrap(), Some((3, 0)));
    drop(loaded);

    for bad_meta in [
        make_metadata(Some("other-build"), "seconds", &[10], &[8], false, true, false),
        make_metadata(None, "seconds", &[10], &[8], false, true, false),
        make_metadata(Some(BUILD), "milliseconds", &[10], &[8], false, true, false),
        make_metadata(Some(BUILD), "seconds", &[10], &[8], true, true, false),
        make_metadata(Some(BUILD), "seconds", &[11], &[8], false, true, false),
    ] {
        assert!(EdgeVersions::load_all(dir.path(), &bad_meta).is_err());
    }

    let check_bad_manifest = |mutate: fn(&mut EdgeVersionsManifest)| {
        let mut m = valid_manifest.clone();
        mutate(&mut m);
        write_edge_manifest(&edges_root, &m).unwrap();
        assert!(EdgeVersions::load_all(dir.path(), &meta_ok).is_err());
    };
    check_bad_manifest(|m| m.format_version = 2);
    check_bad_manifest(|m| {
        m.relations.insert(
            "NonExistent_rel".into(),
            rel_meta(EdgeVersionDirection::Forward, "Orders", "Users", false, vec![]),
        );
    });
    check_bad_manifest(|m| m.relations.get_mut(FWD_REL).unwrap().src_type = "Users".into());
    check_bad_manifest(|m| m.relations.get_mut(FWD_REL).unwrap().dst_type = "Orders".into());

    write_edge_manifest(&edges_root, &valid_manifest).unwrap();
    for (file, bad_bytes) in [
        ("has_edges.bin", [fs::read(fwd_dir.join("has_edges.bin")).unwrap(), vec![0]].concat()),
        ("offsets.bin", [8u64.to_le_bytes(), 8u64.to_le_bytes()].concat()),
    ] {
        let path = fwd_dir.join(file);
        let orig = fs::read(&path).unwrap();
        fs::write(&path, bad_bytes).unwrap();
        assert!(
            ShardEdgeVersions::open(&fwd_dir, &fwd_shard_meta, EdgeVersionDirection::Forward, false)
                .is_err()
        );
        fs::write(&path, orig).unwrap();
    }
}

#[test]
fn atomic_publish_with_staging_and_graph_reader_integration() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source_root = dir.path().join("src");
    let index_root = dir.path().join("index");
    fs::create_dir_all(source_root.join("fwd"))?;
    fs::create_dir_all(source_root.join("rev"))?;

    let metadata = make_metadata(Some(BUILD), "seconds", &[6], &[4], false, false, true);
    GraphIndexBuilder::from_metadata(
        metadata.clone(),
        GraphDataSource::Local { root: source_root },
        &index_root,
    )
    .build(None)?;

    let ctx = RowPackContext {
        version: 3,
        columns: vec![
            ColumnContext {
                name: "id".into(),
                logical_type: IngestedType::Int64,
                encoding: ColumnEncoding::Int { signed: true, varint: true, bits: 64 },
            },
            ColumnContext {
                name: "tier".into(),
                logical_type: IngestedType::String,
                encoding: ColumnEncoding::String {
                    encoding: StringEncoding::Dict { values: vec![b"latest".to_vec()] },
                },
            },
        ],
        estimated_row_bytes: 0,
    };
    let encoder = RowPackEncoder::new(ctx.clone())?;
    let decoder = RowPackDecoder::new(ctx)?;
    let encode_user = |tier: &str| -> Vec<u8> {
        let mut scratch = RowPackScratch::new(encoder.context());
        let mut row = Vec::new();
        encoder
            .encode_row_into(&[ValueRef::Int64(1), ValueRef::String(tier)], &mut row, &mut scratch)
            .unwrap();
        row
    };
    let base_user_row = encode_user("latest");

    let publish = |tier: &str, dst_at_100: u64| -> Result<()> {
        let old_row = encode_user(tier);
        let mut cells: Vec<CellRef<'_>> = Vec::new();
        decoder.row_cells(&old_row, &[1], &mut cells)?;
        let mut batch = EntryBatch::default();
        batch.push(&decoder, 1, &[50], &[(1, &[(0usize, cells[0])])])?;
        let tables = BTreeMap::from([(
            "Users".into(),
            TableVersionsInput {
                changed_columns: vec!["tier".into()],
                shards: vec![ShardVersionsInput { shard: 0, nodes: 4, batches: vec![batch] }],
            },
        )]);

        write_versions_with_staging(
            &index_root,
            BUILD,
            TimeUnit::Seconds,
            json!({}),
            &tables,
            b"{}",
            |staging_dir| {
                let edges_root = staging_dir.join(EDGE_VERSIONS_DIR);
                let mut fw =
                    ForwardShardWriter::create(&relation_shard_dir(&edges_root, FWD_REL, 0), 0, 6, false)?;
                fw.push(&fwd_entry(2, &[(100, dst_at_100, 0)], false))?;
                let fwd_meta = fw.finish()?;

                let mut rw =
                    ReverseShardWriter::create(&relation_shard_dir(&edges_root, REV_REL, 0), 0, 4, false)?;
                rw.push(&ReverseEdgeEntry {
                    local: dst_at_100,
                    open: vec![rev_iv(2, 100, i64::MAX, 0)],
                    closed: vec![],
                })?;
                let rev_meta = rw.finish()?;

                write_edge_manifest(
                    &edges_root,
                    &EdgeVersionsManifest {
                        format_version: EDGE_VERSIONS_FORMAT_VERSION,
                        base_index_build_id: BUILD.into(),
                        timestamp_unit: TimeUnit::Seconds,
                        relations: BTreeMap::from([
                            (FWD_REL.into(), rel_meta(EdgeVersionDirection::Forward, "Orders", "Users", false, vec![fwd_meta])),
                            (REV_REL.into(), rel_meta(EdgeVersionDirection::Reverse, "Users", "Orders", false, vec![rev_meta])),
                        ]),
                    },
                )
            },
        )?;
        Ok(())
    };

    publish("v1", 1)?;
    let meta_path = index_root.join("index_metadata.json");
    {
        let reader1 = GraphIndexReader::open(&meta_path, &index_root)?;
        assert!(reader1.has_versions() && reader1.has_edge_versions());
        assert_eq!(reader1.all_edge_versions().len(), 2);
        assert_eq!(reader1.edge_versions(FWD_REL).unwrap().shard(0).unwrap().forward_at(2, 150)?, Some((1, 0)));
        let orders_tbl = reader1.table("Orders").unwrap();
        assert!(!orders_tbl.has_versions() && orders_tbl.has_edge_versions());
        assert_eq!(orders_tbl.edge_versions_for_relation(0).unwrap().shard(0).unwrap().forward_at(2, 150)?, Some((1, 0)));
        let users_tbl = reader1.table("Users").unwrap();
        assert!(users_tbl.has_versions() && users_tbl.has_edge_versions());
        let mut out = Vec::new();
        assert_eq!(users_tbl.shard_versions(0).unwrap().row(&decoder, 1, 1, &base_user_row, &mut out)?, encode_user("v1"));
    }

    // Atomic generation 2 swap replaces both node and edge versions
    publish("v2", 3)?;
    let mut out = Vec::new();
    assert_eq!(
        TableVersions::load_all(&index_root, &metadata)?["Users"]
            .shard(0)
            .unwrap()
            .row(&decoder, 1, 1, &base_user_row, &mut out)?,
        encode_user("v2")
    );
    let reader2 = GraphIndexReader::open(&meta_path, &index_root)?;
    assert_eq!(reader2.edge_versions(FWD_REL).unwrap().shard(0).unwrap().forward_at(2, 150)?, Some((3, 0)));
    assert_eq!(
        collect_reverse(reader2.edge_versions(REV_REL).unwrap().shard(0).unwrap(), 3, 150, None, None)?,
        vec![(2, 0)]
    );
    assert!(fs::read_dir(&index_root)?.all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".versions-")));

    let subset = HashSet::from(["Orders".into()]);
    let subset_reader = GraphIndexReader::open_subset(&meta_path, &index_root, &subset)?;
    assert!(subset_reader.has_edge_versions());
    assert!(subset_reader.edge_versions(FWD_REL).is_some());
    assert!(subset_reader.edge_versions(REV_REL).is_none());
    assert!(subset_reader.table("Orders").unwrap().has_edge_versions());

    let no_ver_reader = GraphIndexReader::open_subset_without_versions(&meta_path, &index_root, &subset)?;
    assert!(!no_ver_reader.has_versions() && !no_ver_reader.has_edge_versions());
    assert!(!no_ver_reader.table("Orders").unwrap().has_edge_versions());
    Ok(())
}

#[test]
fn forward_visit_in_range_and_change_ticks_match_oracle() {
    for has_sort_key in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let shard_dir = dir.path().join(if has_sort_key { "fwd_sk" } else { "fwd_nosk" });

        // Local 1 has initial pre-history sentinel i64::MIN, a NULL_DST gap at [200, 300),
        // and transitions at 100, 200, 300, 400. Local 0 is absent.
        let times = vec![i64::MIN, 100, 200, 300, 400];
        let dsts = vec![10, 20, NULL_DST, 30, 40];
        let sort_keys = if has_sort_key {
            vec![1000, 2000, 0, 3000, 4000]
        } else {
            vec![]
        };

        let mut writer = ForwardShardWriter::create(&shard_dir, 0, 4, has_sort_key).unwrap();
        writer
            .push(&ForwardEdgeEntry {
                local: 1,
                times: times.clone(),
                dsts: dsts.clone(),
                sort_keys: sort_keys.clone(),
            })
            .unwrap();
        let meta = writer.finish().unwrap();
        let reader =
            ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Forward, has_sort_key)
                .unwrap();

        // Absent node returns Ok(None) for forward_visit_in_range and pushes no change ticks.
        assert_eq!(
            reader
                .forward_visit_in_range(0, None, 500, |_, _, _, _| Ok(true))
                .unwrap(),
            None
        );
        let mut absent_ticks = Vec::new();
        reader
            .forward_change_ticks_in_range(0, None, 500, &mut absent_ticks)
            .unwrap();
        assert!(absent_ticks.is_empty());

        let points = [-10i64, 99, 100, 101, 199, 200, 201, 299, 300, 301, 399, 400, 401];
        let lo_opts: Vec<Option<i64>> = std::iter::once(None)
            .chain(points.iter().copied().map(Some))
            .collect();

        for &lo in &lo_opts {
            for &hi in &points {
                let mut got = Vec::new();
                let present = reader
                    .forward_visit_in_range(1, lo, hi, |ts, te, dst, sk| {
                        got.push((ts, te, dst, sk));
                        Ok(true)
                    })
                    .unwrap();
                assert_eq!(present, Some(()));

                let mut want = Vec::new();
                if lo.map_or(true, |l| l < hi) {
                    let lo_inc = lo.map(|l| l + 1);
                    for i in (0..times.len()).rev() {
                        let ts = times[i];
                        let te = times.get(i + 1).copied();
                        if dsts[i] != NULL_DST
                            && ts <= hi
                            && lo_inc.map_or(true, |l| te.map_or(true, |e| e > l))
                        {
                            let sk = if has_sort_key { sort_keys[i] } else { 0 };
                            want.push((ts, te, dsts[i], sk));
                        }
                    }
                }
                assert_eq!(got, want, "has_sort_key={has_sort_key} lo={lo:?} hi={hi}");

                let mut got_ticks = Vec::new();
                reader
                    .forward_change_ticks_in_range(1, lo, hi, &mut got_ticks)
                    .unwrap();
                let want_ticks: Vec<i64> = if lo.map_or(true, |l| l < hi) {
                    times
                        .iter()
                        .rev()
                        .copied()
                        .filter(|&t| t != i64::MIN && t != i64::MAX && t <= hi && lo.map_or(true, |l| t > l))
                        .collect()
                } else {
                    Vec::new()
                };
                assert_eq!(
                    got_ticks, want_ticks,
                    "ticks has_sort_key={has_sort_key} lo={lo:?} hi={hi}"
                );
            }
        }

        // Early exit on Ok(false) yields newest-first (descending)
        let mut early = Vec::new();
        reader
            .forward_visit_in_range(1, None, 500, |_, _, dst, _| {
                early.push(dst);
                Ok(early.len() < 2)
            })
            .unwrap();
        assert_eq!(early, vec![40, 30]);
    }
}

#[test]
fn reverse_visit_overlapping_matches_oracle_across_blocks() {
    for has_sort_key in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let shard_dir = dir.path().join(if has_sort_key { "rev_ov_sk" } else { "rev_ov_nosk" });

        // 260 closed edges spanning 5 blocks + open edges (including bounce src_id=42).
        let mut closed = Vec::new();
        for i in 0..260usize {
            let block = i / REV_BLOCK_SIZE;
            let (t_start, t_end) = match block {
                0 => (900 - (i as i64), 950 - (i as i64) / 2),
                1 => (600 - ((i - 64) as i64), 640 - ((i - 64) as i64) / 3),
                2 => (400 - ((i - 128) as i64), 700),
                3 => (200 - ((i - 192) as i64), 220 - ((i - 192) as i64) / 4),
                _ => (50 - ((i - 256) as i64), 80),
            };
            let sk = if has_sort_key {
                (1000 - (i as u64) * 3) << 16
            } else {
                0
            };
            closed.push(ReverseEdgeInterval {
                src_id: 1000 + i as u64,
                t_start,
                t_end,
                sort_key: sk,
            });
        }
        // Bounced node 42: closed [100, 300) AND open [600, MAX)
        closed.push(ReverseEdgeInterval {
            src_id: 42,
            t_start: 100,
            t_end: 300,
            sort_key: if has_sort_key { 500 << 16 } else { 0 },
        });
        let mut open = vec![
            ReverseEdgeInterval {
                src_id: 42,
                t_start: 600,
                t_end: i64::MAX,
                sort_key: if has_sort_key { 500 << 16 } else { 0 },
            },
            ReverseEdgeInterval {
                src_id: 7,
                t_start: 150,
                t_end: i64::MAX,
                sort_key: if has_sort_key { 900 << 16 } else { 0 },
            },
            ReverseEdgeInterval {
                src_id: 8,
                t_start: i64::MIN,
                t_end: i64::MAX,
                sort_key: if has_sort_key { 200 << 16 } else { 0 },
            },
        ];

        if has_sort_key {
            closed.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
            open.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
        } else {
            closed.sort_by_key(|e| (Reverse(e.t_start), e.src_id));
            open.sort_by_key(|e| (Reverse(e.t_start), e.src_id));
        }

        let mut writer = ReverseShardWriter::create(&shard_dir, 0, 8, has_sort_key).unwrap();
        writer
            .push(&ReverseEdgeEntry {
                local: 3,
                open: open.clone(),
                closed: closed.clone(),
            })
            .unwrap();
        let meta = writer.finish().unwrap();
        let reader =
            ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Reverse, has_sort_key)
                .unwrap();

        let windows: &[(Option<i64>, i64)] = &[
            (None, 50),
            (None, 1000),
            (Some(0), 1000),
            (Some(100), 300),
            (Some(299), 300),
            (Some(300), 599),
            (Some(300), 600),
            (Some(500), 650),
            (Some(650), 650), // empty
            (Some(800), 700), // empty
        ];

        for &(lo, hi) in windows {
            let mut got = Vec::new();
            reader
                .reverse_visit_overlapping(3, lo, hi, None, None, |src, sk, ts, te| {
                    got.push((src, sk, ts, te));
                    Ok(true)
                })
                .unwrap();

            let mut want: Vec<ReverseEdgeInterval> = if lo.map_or(true, |l| l < hi) {
                let lo_inc = lo.map(|l| l + 1);
                open.iter()
                    .copied()
                    .filter(|e| e.t_start <= hi)
                    .chain(closed.iter().copied().filter(|e| {
                        e.t_start <= hi && lo_inc.map_or(true, |l| e.t_end > l)
                    }))
                    .collect()
            } else {
                Vec::new()
            };
            if has_sort_key {
                want.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
            } else {
                want.sort_by_key(|e| (Reverse(e.t_start), e.src_id));
            }
            let want_tuples: Vec<(u64, u64, i64, i64)> = want
                .into_iter()
                .map(|e| (e.src_id, if has_sort_key { e.sort_key } else { 0 }, e.t_start, e.t_end))
                .collect();
            assert_eq!(got, want_tuples, "has_sort_key={has_sort_key} lo={lo:?} hi={hi}");

            // Check limit=3
            let mut limited = Vec::new();
            reader
                .reverse_visit_overlapping(3, lo, hi, None, Some(3), |src, sk, ts, te| {
                    limited.push((src, sk, ts, te));
                    Ok(true)
                })
                .unwrap();
            assert_eq!(limited, want_tuples.iter().take(3).copied().collect::<Vec<_>>());
        }
    }
}

#[test]
fn edge_versions_discrete_tick_boundary_and_sentinel_filtering() {
    let dir = tempfile::tempdir().unwrap();

    // Forward: interval [50, 101) -> dst 10 (NOT active in (100, 200]),
    //          interval [50, 102) -> dst 20 (active at tick 101 in (100, 200]).
    let fwd_dir = dir.path().join("fwd_boundary");
    let mut fw = ForwardShardWriter::create(&fwd_dir, 0, 4, false).unwrap();
    fw.push(&ForwardEdgeEntry {
        local: 0,
        times: vec![50, 101],
        dsts: vec![10, NULL_DST],
        sort_keys: vec![],
    })
    .unwrap();
    fw.push(&ForwardEdgeEntry {
        local: 1,
        times: vec![50, 102],
        dsts: vec![20, NULL_DST],
        sort_keys: vec![],
    })
    .unwrap();
    fw.push(&ForwardEdgeEntry {
        local: 2,
        times: vec![i64::MIN, 150, i64::MAX],
        dsts: vec![1, 2, 3],
        sort_keys: vec![],
    })
    .unwrap();
    let fmeta = fw.finish().unwrap();
    let fr = ShardEdgeVersions::open(&fwd_dir, &fmeta, EdgeVersionDirection::Forward, false).unwrap();

    let mut f0 = Vec::new();
    fr.forward_visit_in_range(0, Some(100), 200, |_, _, dst, _| {
        f0.push(dst);
        Ok(true)
    })
    .unwrap();
    assert!(f0.is_empty(), "[50, 101) must NOT overlap (100, 200]");

    let mut f1 = Vec::new();
    fr.forward_visit_in_range(1, Some(100), 200, |_, _, dst, _| {
        f1.push(dst);
        Ok(true)
    })
    .unwrap();
    assert_eq!(f1, vec![20], "[50, 102) MUST overlap (100, 200] at tick 101");

    let mut fticks = Vec::new();
    fr.forward_change_ticks_in_range(2, None, i64::MAX, &mut fticks)
        .unwrap();
    assert_eq!(fticks, vec![150]);

    // Reverse: closed [50, 101) -> src 10 (NOT yielded for (100, 200]),
    //          closed [50, 102) -> src 20 (yielded for (100, 200]).
    let rev_dir = dir.path().join("rev_boundary");
    let mut rw = ReverseShardWriter::create(&rev_dir, 0, 2, true).unwrap();
    let mut closed = vec![
        ReverseEdgeInterval {
            src_id: 10,
            t_start: 50,
            t_end: 101,
            sort_key: 500,
        },
        ReverseEdgeInterval {
            src_id: 20,
            t_start: 50,
            t_end: 102,
            sort_key: 400,
        },
        ReverseEdgeInterval {
            src_id: 30,
            t_start: 50,
            t_end: 150,
            sort_key: 900,
        },
    ];
    closed.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));
    rw.push(&ReverseEdgeEntry {
        local: 0,
        open: vec![],
        closed,
    })
    .unwrap();
    let rmeta = rw.finish().unwrap();
    let rr = ShardEdgeVersions::open(&rev_dir, &rmeta, EdgeVersionDirection::Reverse, true).unwrap();

    let mut r_all = Vec::new();
    rr.reverse_visit_overlapping(0, Some(100), 200, None, None, |src, _, _, _| {
        r_all.push(src);
        Ok(true)
    })
    .unwrap();
    assert_eq!(r_all, vec![30, 20], "[50, 101) must NOT overlap (100, 200]");

    // With max_sort_key = Some(600), src 30 (sk=900) is binary-searched past in O(log N).
    let mut r_bounded = Vec::new();
    rr.reverse_visit_overlapping_with_max_sk(0, Some(100), 200, None, Some(600), None, |src, _, _, _| {
        r_bounded.push(src);
        Ok(true)
    })
    .unwrap();
    assert_eq!(r_bounded, vec![20]);
}

#[test]
fn reverse_shard_records_time_bounds_and_rejects_empty_entry_on_read() {
    let dir = tempfile::tempdir().unwrap();
    let rev_dir = dir.path().join("rev_bounds");
    let mut rw = ReverseShardWriter::create(&rev_dir, 0, 2, false).unwrap();
    rw.push(&ReverseEdgeEntry {
        local: 0,
        open: vec![ReverseEdgeInterval {
            src_id: 1,
            t_start: i64::MIN,
            t_end: i64::MAX,
            sort_key: 0,
        }],
        closed: vec![ReverseEdgeInterval {
            src_id: 2,
            t_start: 100,
            t_end: 250,
            sort_key: 0,
        }],
    })
    .unwrap();
    rw.push(&ReverseEdgeEntry {
        local: 1,
        open: vec![ReverseEdgeInterval {
            src_id: 3,
            t_start: 50,
            t_end: i64::MAX,
            sort_key: 0,
        }],
        closed: vec![],
    })
    .unwrap();
    let meta = rw.finish().unwrap();
    assert_eq!(meta.min_changed_at, Some(50));
    assert_eq!(meta.max_changed_at, Some(250));

    // Corrupt reverse entry with open_count == 0 && closed_count == 0 must fail closed.
    let corrupt_dir = dir.path().join("rev_corrupt");
    let mut cw = ReverseShardWriter::create(&corrupt_dir, 0, 1, false).unwrap();
    cw.push(&ReverseEdgeEntry {
        local: 0,
        open: vec![ReverseEdgeInterval {
            src_id: 1,
            t_start: 10,
            t_end: i64::MAX,
            sort_key: 0,
        }],
        closed: vec![],
    })
    .unwrap();
    let cmeta = cw.finish().unwrap();
    std::fs::write(corrupt_dir.join("entries.bin"), [0u8; 8]).unwrap();
    let offsets: Vec<u8> = [0u64, 8u64].iter().flat_map(|o| o.to_le_bytes()).collect();
    std::fs::write(corrupt_dir.join("offsets.bin"), offsets).unwrap();
    let cr = ShardEdgeVersions::open(&corrupt_dir, &cmeta, EdgeVersionDirection::Reverse, false)
        .unwrap();
    assert!(cr
        .reverse_visit_at(0, 100, None, None, |_, _| Ok(true))
        .is_err());
}

#[test]
fn edge_versions_load_filtered_enforces_required_and_non_empty_relations() {
    let dir = tempfile::tempdir().unwrap();
    let meta = DatasetMetadata {
        dataset_name: "test".into(),
        index_build_id: Some("b1".into()),
        parent_index_build_id: None,
        timestamp_unit: TimeUnit::Seconds,
        required_features: vec![],
        node_types: vec![],
        edge_relations: vec![],
    };

    // Missing manifest: optional -> empty, required -> Err.
    assert!(EdgeVersions::load_filtered(dir.path(), &meta, None, false)
        .unwrap()
        .is_empty());
    assert!(EdgeVersions::load_filtered(dir.path(), &meta, None, true).is_err());

    // Empty relations manifest: optional -> empty, required -> Err.
    let edges_root = dir.path().join("versions").join("_edges");
    let em = EdgeVersionsManifest {
        format_version: EDGE_VERSIONS_FORMAT_VERSION,
        base_index_build_id: "b1".into(),
        timestamp_unit: TimeUnit::Seconds,
        relations: BTreeMap::new(),
    };
    write_edge_manifest(&edges_root, &em).unwrap();
    assert!(EdgeVersions::load_filtered(dir.path(), &meta, None, false)
        .unwrap()
        .is_empty());
    assert!(EdgeVersions::load_filtered(dir.path(), &meta, None, true).is_err());
}
