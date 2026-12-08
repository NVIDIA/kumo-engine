// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use diskgraph_core::metadata::{
    DatasetMetadata, EdgeRelationMetadata, EdgeSortKeyMetadata, EdgeSortKeyTimestampEncoding,
    EdgeSortKeyTimestampKind, EdgeSortKeyTimestampMetadata, EdgeSortKeyWeightEncoding,
    EdgeSortKeyWeightKind, EdgeSortKeyWeightMetadata, EdgeStorageFormat, NodeShardMetadata,
    NodeTypeMetadata,
};
use diskgraph_core::sortkey::{ordered_signed_to_u64, SortKeyDecoder};
use diskgraph_core::time::TimeUnit;
use diskgraph_index::edge_versions::{
    relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersions,
    EdgeVersionsManifest, ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta,
    ReverseEdgeEntry, ReverseEdgeInterval, ReverseShardWriter, ShardEdgeVersions,
    EDGE_VERSIONS_DIR, EDGE_VERSIONS_FORMAT_VERSION, NULL_DST, REV_BLOCK_SIZE,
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
use std::path::Path;

const BUILD: &str = "build-edges-1";

fn make_sort_key_meta(anchor: i64, step: i64) -> EdgeSortKeyMetadata {
    EdgeSortKeyMetadata {
        width_bits: 64,
        timestamp: Some(EdgeSortKeyTimestampMetadata {
            table: "Orders".to_string(),
            column: "created_at".to_string(),
            encoding: EdgeSortKeyTimestampEncoding {
                kind: EdgeSortKeyTimestampKind::Int32,
                anchor,
                step,
            },
        }),
        weight: Some(EdgeSortKeyWeightMetadata {
            table: "Orders".to_string(),
            expr: "w".to_string(),
            encoding: EdgeSortKeyWeightEncoding {
                dtype: EdgeSortKeyWeightKind::UInt32,
            },
        }),
    }
}

fn encode_ts_weight_key(anchor: i64, step: i64, ts: Option<i64>, weight: u32) -> u64 {
    let delta = match ts {
        Some(t) => (t - anchor) / step,
        None => i32::MIN as i64,
    };
    let ts_enc = ordered_signed_to_u64(delta, 32);
    (ts_enc << 32) | u64::from(weight)
}

fn make_metadata(
    build: Option<&str>,
    clock: &str,
    orders_shards: &[u64],
    users_shards: &[u64],
    fwd_has_sk: bool,
    rev_has_sk: bool,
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
                "name": "Orders_user_id_Users",
                "src_type": "Orders",
                "dst_type": "Users",
                "shards": [],
                "dest_sort_key_bits": if fwd_has_sk { json!(64) } else { json!(null) }
            },
            {
                "name": "Users_rev_Orders_user_id",
                "src_type": "Users",
                "dst_type": "Orders",
                "shards": [],
                "dest_sort_key_bits": if rev_has_sk { json!(64) } else { json!(null) }
            }
        ]
    }))
    .unwrap()
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn forward_round_trip_without_and_with_sort_key() {
    let dir = tempfile::tempdir().unwrap();
    let edges_root = dir.path().join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);

    for has_sort_key in [false, true] {
        let shard_dir = relation_shard_dir(&edges_root, "Orders_user_id_Users", 0);
        let _ = fs::remove_dir_all(&shard_dir);
        let mut writer = ForwardShardWriter::create(&shard_dir, 0, 140, has_sort_key).unwrap();

        let mk_sk = |vals: &[u64]| -> Vec<u64> {
            if has_sort_key {
                vals.to_vec()
            } else {
                Vec::new()
            }
        };

        // local 0: unmutated from i64::MIN
        writer
            .push(&ForwardEdgeEntry {
                local: 0,
                times: vec![i64::MIN],
                dsts: vec![42],
                sort_keys: mk_sk(&[700]),
            })
            .unwrap();

        // local 3: multi-transition timeline
        writer
            .push(&ForwardEdgeEntry {
                local: 3,
                times: vec![100, 200, 350],
                dsts: vec![10, 20, 30],
                sort_keys: mk_sk(&[111, 222, 333]),
            })
            .unwrap();

        // local 63, 64, 128: rank across 64-bit word boundaries + NULL_DST transitions
        // local 63: starts NULL -> set -> NULL -> set again
        writer
            .push(&ForwardEdgeEntry {
                local: 63,
                times: vec![10, 50, 100, 200],
                dsts: vec![NULL_DST, 77, NULL_DST, 88],
                sort_keys: mk_sk(&[0, 500, 0, 900]),
            })
            .unwrap();

        writer
            .push(&ForwardEdgeEntry {
                local: 64,
                times: vec![i64::MIN, 500],
                dsts: vec![NULL_DST, 99],
                sort_keys: mk_sk(&[0, 999]),
            })
            .unwrap();

        writer
            .push(&ForwardEdgeEntry {
                local: 128,
                times: vec![1000],
                dsts: vec![1234],
                sort_keys: mk_sk(&[4321]),
            })
            .unwrap();

        let meta = writer.finish().unwrap();
        assert_eq!(meta.shard, 0);
        assert_eq!(meta.nodes, 140);
        assert_eq!(meta.active_nodes, 5);
        assert_eq!(meta.entries, 1 + 3 + 4 + 2 + 1);

        let reader = ShardEdgeVersions::open(
            &shard_dir,
            &meta,
            EdgeVersionDirection::Forward,
            has_sort_key,
        )
        .unwrap();
        assert_eq!(reader.direction(), EdgeVersionDirection::Forward);
        assert_eq!(reader.has_sort_key(), has_sort_key);

        let sk = |v: u64| if has_sort_key { v } else { 0 };

        // local 0: always live from i64::MIN
        for tau in [i64::MIN, -100, 0, 100, i64::MAX] {
            assert_eq!(reader.forward_at(0, tau).unwrap(), Some((42, sk(700))));
        }

        // local 3: boundary checks tau == t_i - 1 vs tau == t_i
        assert_eq!(reader.forward_at(3, i64::MIN).unwrap(), None);
        assert_eq!(reader.forward_at(3, 99).unwrap(), None);
        assert_eq!(reader.forward_at(3, 100).unwrap(), Some((10, sk(111))));
        assert_eq!(reader.forward_at(3, 199).unwrap(), Some((10, sk(111))));
        assert_eq!(reader.forward_at(3, 200).unwrap(), Some((20, sk(222))));
        assert_eq!(reader.forward_at(3, 349).unwrap(), Some((20, sk(222))));
        assert_eq!(reader.forward_at(3, 350).unwrap(), Some((30, sk(333))));
        assert_eq!(reader.forward_at(3, i64::MAX).unwrap(), Some((30, sk(333))));

        // local 63: NULL -> 77 -> NULL -> 88
        assert_eq!(reader.forward_at(63, 9).unwrap(), None);
        assert_eq!(reader.forward_at(63, 10).unwrap(), None);
        assert_eq!(reader.forward_at(63, 49).unwrap(), None);
        assert_eq!(reader.forward_at(63, 50).unwrap(), Some((77, sk(500))));
        assert_eq!(reader.forward_at(63, 99).unwrap(), Some((77, sk(500))));
        assert_eq!(reader.forward_at(63, 100).unwrap(), None);
        assert_eq!(reader.forward_at(63, 199).unwrap(), None);
        assert_eq!(reader.forward_at(63, 200).unwrap(), Some((88, sk(900))));
        assert_eq!(reader.forward_at(63, i64::MAX).unwrap(), Some((88, sk(900))));

        // local 64: starts NULL at i64::MIN, becomes 99 at 500
        assert_eq!(reader.forward_at(64, i64::MIN).unwrap(), None);
        assert_eq!(reader.forward_at(64, 499).unwrap(), None);
        assert_eq!(reader.forward_at(64, 500).unwrap(), Some((99, sk(999))));

        // local 128
        assert_eq!(reader.forward_at(128, 999).unwrap(), None);
        assert_eq!(reader.forward_at(128, 1000).unwrap(), Some((1234, sk(4321))));

        // inactive nodes (bit == 0)
        for inactive in [1, 2, 4, 62, 65, 127, 129, 139] {
            for tau in [i64::MIN, 0, 500, i64::MAX] {
                assert_eq!(reader.forward_at(inactive, tau).unwrap(), None);
            }
        }

        // out-of-range node and wrong direction
        assert!(reader.forward_at(140, 0).is_err());
        assert!(reader.forward_override_at(140, 0).is_err());
        assert!(reader.contains(140).is_err());
        assert!(reader
            .reverse_visit_at(0, 0, None, None, |_, _| Ok(true))
            .is_err());
    }
}

#[test]
fn contains_and_forward_override_at_distinguish_absent_null_and_present() {
    let dir = tempfile::tempdir().unwrap();
    let edges_root = dir.path().join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);

    for has_sort_key in [false, true] {
        let shard_dir = relation_shard_dir(&edges_root, "Orders_user_id_Users", 0);
        let _ = fs::remove_dir_all(&shard_dir);
        let mut writer = ForwardShardWriter::create(&shard_dir, 0, 132, has_sort_key).unwrap();
        let mk_sk = |vals: &[u64]| -> Vec<u64> {
            if has_sort_key {
                vals.to_vec()
            } else {
                Vec::new()
            }
        };

        // Active nodes across 64-bit word boundaries: 0, 63, 64, 128
        // local 0: starts at t=100 (tau < 100 -> overridden NULL), becomes NULL_DST at t=200, then dst=55 at t=300
        writer
            .push(&ForwardEdgeEntry {
                local: 0,
                times: vec![100, 200, 300],
                dsts: vec![10, NULL_DST, 55],
                sort_keys: mk_sk(&[101, 0, 303]),
            })
            .unwrap();
        writer
            .push(&ForwardEdgeEntry {
                local: 63,
                times: vec![i64::MIN],
                dsts: vec![NULL_DST],
                sort_keys: mk_sk(&[0]),
            })
            .unwrap();
        writer
            .push(&ForwardEdgeEntry {
                local: 64,
                times: vec![50],
                dsts: vec![77],
                sort_keys: mk_sk(&[777]),
            })
            .unwrap();
        writer
            .push(&ForwardEdgeEntry {
                local: 128,
                times: vec![10, 20],
                dsts: vec![NULL_DST, 88],
                sort_keys: mk_sk(&[0, 888]),
            })
            .unwrap();

        let meta = writer.finish().unwrap();
        let reader = ShardEdgeVersions::open(
            &shard_dir,
            &meta,
            EdgeVersionDirection::Forward,
            has_sort_key,
        )
        .unwrap();
        let sk = |v: u64| if has_sort_key { v } else { 0 };

        // contains() across active & inactive nodes + word boundaries
        for local in 0..132u64 {
            let expected = matches!(local, 0 | 63 | 64 | 128);
            assert_eq!(reader.contains(local).unwrap(), expected, "local {local}");
        }
        assert!(reader.contains(132).is_err());

        // Inactive nodes -> Ok(None) (caller falls through to base CSR)
        for inactive in [1, 2, 62, 65, 127, 129, 131] {
            for tau in [i64::MIN, 0, 100, 250, i64::MAX] {
                assert_eq!(
                    reader.forward_override_at(inactive, tau).unwrap(),
                    None,
                    "inactive local {inactive} at tau {tau}"
                );
                assert_eq!(reader.forward_at(inactive, tau).unwrap(), None);
            }
        }

        // local 0:
        // tau < times[0] -> Ok(Some(None)) (genuinely no edge, NOT fallback to base CSR!)
        assert_eq!(reader.forward_override_at(0, i64::MIN).unwrap(), Some(None));
        assert_eq!(reader.forward_override_at(0, 99).unwrap(), Some(None));
        assert_eq!(reader.forward_at(0, 99).unwrap(), None);
        // [100, 200) -> Some(Some((10, sk(101))))
        assert_eq!(
            reader.forward_override_at(0, 100).unwrap(),
            Some(Some((10, sk(101))))
        );
        assert_eq!(
            reader.forward_override_at(0, 199).unwrap(),
            Some(Some((10, sk(101))))
        );
        // [200, 300) -> NULL_DST -> Ok(Some(None))
        assert_eq!(reader.forward_override_at(0, 200).unwrap(), Some(None));
        assert_eq!(reader.forward_override_at(0, 299).unwrap(), Some(None));
        assert_eq!(reader.forward_at(0, 250).unwrap(), None);
        // [300, ..) -> Some(Some((55, sk(303))))
        assert_eq!(
            reader.forward_override_at(0, 300).unwrap(),
            Some(Some((55, sk(303))))
        );
        assert_eq!(
            reader.forward_override_at(0, i64::MAX).unwrap(),
            Some(Some((55, sk(303))))
        );

        // local 63: always NULL_DST -> always Some(None)
        for tau in [i64::MIN, 0, i64::MAX] {
            assert_eq!(reader.forward_override_at(63, tau).unwrap(), Some(None));
            assert_eq!(reader.forward_at(63, tau).unwrap(), None);
        }

        // local 64: before 50 -> Some(None); at/after 50 -> Some(Some((77, sk(777))))
        assert_eq!(reader.forward_override_at(64, 49).unwrap(), Some(None));
        assert_eq!(
            reader.forward_override_at(64, 50).unwrap(),
            Some(Some((77, sk(777))))
        );

        // local 128: before 10 -> Some(None), [10, 20) -> Some(None), >= 20 -> Some(Some((88, sk(888))))
        assert_eq!(reader.forward_override_at(128, 9).unwrap(), Some(None));
        assert_eq!(reader.forward_override_at(128, 10).unwrap(), Some(None));
        assert_eq!(
            reader.forward_override_at(128, 20).unwrap(),
            Some(Some((88, sk(888))))
        );
    }

    // Reverse shard: contains() works across word boundaries; forward_override_at() errors
    let rev_dir = relation_shard_dir(&edges_root, "Users_rev_Orders_user_id", 0);
    let mut rw = ReverseShardWriter::create(&rev_dir, 0, 130, false).unwrap();
    for local in [0u64, 63, 64, 129] {
        rw.push(&ReverseEdgeEntry {
            local,
            open: vec![ReverseEdgeInterval {
                src_id: local + 10,
                t_start: 100,
                t_end: i64::MAX,
                sort_key: 0,
            }],
            closed: vec![],
        })
        .unwrap();
    }
    let rev_meta = rw.finish().unwrap();
    let rev_reader =
        ShardEdgeVersions::open(&rev_dir, &rev_meta, EdgeVersionDirection::Reverse, false).unwrap();
    for local in 0..130u64 {
        let expected = matches!(local, 0 | 63 | 64 | 129);
        assert_eq!(rev_reader.contains(local).unwrap(), expected);
    }
    assert!(rev_reader.contains(130).is_err());
    assert!(rev_reader.forward_override_at(0, 100).is_err());
}

fn brute_force_reverse(
    open: &[ReverseEdgeInterval],
    closed: &[ReverseEdgeInterval],
    has_sort_key: bool,
    tau: i64,
    decoder: Option<&SortKeyDecoder>,
) -> Vec<(u64, u64)> {
    let mut live: Vec<ReverseEdgeInterval> = open
        .iter()
        .copied()
        .filter(|e| {
            let sk_ok = !has_sort_key
                || decoder
                    .and_then(|d| d.decode(e.sort_key).0)
                    .map_or(true, |ts| ts <= tau);
            e.t_start <= tau && sk_ok
        })
        .chain(closed.iter().copied().filter(|e| {
            let sk_ok = !has_sort_key
                || decoder
                    .and_then(|d| d.decode(e.sort_key).0)
                    .map_or(true, |ts| ts <= tau);
            e.t_start <= tau && tau < e.t_end && sk_ok
        }))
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
fn reverse_round_trip_no_sort_key_many_blocks_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let shard_dir = dir.path().join("rev_no_sk");

    // Create 260 closed edges spanning 5 blocks (64 * 4 + 4) with distinct time clusters
    // so block_max_t_end <= tau AND block_min_t_start > tau both skip whole blocks.
    let mut closed = Vec::new();
    for i in 0..260usize {
        let block = i / REV_BLOCK_SIZE;
        // Higher block index -> older t_start (since sorted by t_start DESC)
        let (t_start, t_end) = match block {
            0 => (900 - (i as i64), 950 - (i as i64) / 2), // [837..950]
            1 => (600 - ((i - 64) as i64), 640 - ((i - 64) as i64) / 3), // [537..640]
            2 => (400 - ((i - 128) as i64), 700),          // long-lived overlapping block!
            3 => (200 - ((i - 192) as i64), 220 - ((i - 192) as i64) / 4), // [137..220]
            _ => (50 - ((i - 256) as i64), 80),            // [46..80]
        };
        closed.push(ReverseEdgeInterval {
            src_id: 1000 + i as u64,
            t_start,
            t_end,
            sort_key: 0,
        });
    }
    // Add ties on t_start between closed and open
    closed.push(ReverseEdgeInterval {
        src_id: 50,
        t_start: 500,
        t_end: 650,
        sort_key: 0,
    });
    closed.push(ReverseEdgeInterval {
        src_id: 2500,
        t_start: 500,
        t_end: 650,
        sort_key: 0,
    });
    closed.sort_by_key(|e| (Reverse(e.t_start), e.src_id));

    let mut open = vec![
        ReverseEdgeInterval {
            src_id: 1,
            t_start: 920,
            t_end: i64::MAX,
            sort_key: 0,
        },
        ReverseEdgeInterval {
            src_id: 2,
            t_start: 620,
            t_end: i64::MAX,
            sort_key: 0,
        },
        // Ties with closed t_start == 500 (src_id 50 < 100 < 2500)
        ReverseEdgeInterval {
            src_id: 100,
            t_start: 500,
            t_end: i64::MAX,
            sort_key: 0,
        },
        ReverseEdgeInterval {
            src_id: 3,
            t_start: 180,
            t_end: i64::MAX,
            sort_key: 0,
        },
        ReverseEdgeInterval {
            src_id: 4,
            t_start: i64::MIN,
            t_end: i64::MAX,
            sort_key: 0,
        },
    ];
    open.sort_by_key(|e| (Reverse(e.t_start), e.src_id));

    let mut writer = ReverseShardWriter::create(&shard_dir, 0, 16, false).unwrap();
    writer
        .push(&ReverseEdgeEntry {
            local: 5,
            open: open.clone(),
            closed: closed.clone(),
        })
        .unwrap();
    let meta = writer.finish().unwrap();
    assert_eq!(meta.active_nodes, 1);
    assert_eq!(meta.entries, (open.len() + closed.len()) as u64);

    let reader =
        ShardEdgeVersions::open(&shard_dir, &meta, EdgeVersionDirection::Reverse, false).unwrap();
    assert_eq!(reader.direction(), EdgeVersionDirection::Reverse);
    assert!(!reader.has_sort_key());
    assert!(reader.forward_at(5, 0).is_err());

    // Verify EVERY tau from 0..=1000 plus i64::MIN and i64::MAX against brute-force oracle!
    let mut taus: Vec<i64> = (0..=1000).collect();
    taus.push(i64::MIN);
    taus.push(i64::MAX);
    for tau in taus {
        let mut got = Vec::new();
        reader
            .reverse_visit_at(5, tau, None, None, |src_id, sk| {
                got.push((src_id, sk));
                Ok(true)
            })
            .unwrap();
        let want = brute_force_reverse(&open, &closed, false, tau, None);
        assert_eq!(got, want, "mismatch at tau={tau}");
    }

    // Test limit + cutoff rejection (on_edge returning false skips edge without counting toward limit)
    let tau = 550;
    let all = brute_force_reverse(&open, &closed, false, tau, None);
    assert!(all.len() > 20);
    let mut accepted = Vec::new();
    let mut seen = 0usize;
    reader
        .reverse_visit_at(5, tau, None, Some(7), |src_id, sk| {
            seen += 1;
            if src_id % 2 == 0 {
                accepted.push((src_id, sk));
                Ok(true)
            } else {
                Ok(false)
            }
        })
        .unwrap();
    let want_filtered: Vec<_> = all
        .iter()
        .copied()
        .filter(|(src, _)| src % 2 == 0)
        .take(7)
        .collect();
    assert_eq!(accepted, want_filtered);
    assert!(seen >= accepted.len());

    // limit = Some(0) invokes callback 0 times
    let mut zero_calls = 0usize;
    reader
        .reverse_visit_at(5, tau, None, Some(0), |_, _| {
            zero_calls += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(zero_calls, 0);

    // inactive node visits nothing
    let mut inactive_calls = 0usize;
    reader
        .reverse_visit_at(6, tau, None, None, |_, _| {
            inactive_calls += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(inactive_calls, 0);
}

#[test]
fn reverse_round_trip_with_sort_key_and_decoder_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let shard_dir = dir.path().join("rev_with_sk");

    let anchor = 0i64;
    let step = 1i64;
    let sk_meta = make_sort_key_meta(anchor, step);
    let decoder = SortKeyDecoder::new(&sk_meta);

    // 250 closed edges spanning 4 blocks (64, 64, 64, 58), including:
    // - edges whose sort_key timestamp differs from t_start (FK mutated after event creation!)
    // - edges with NaT sort_key timestamp (None)
    // - ties on sort_key broken by t_start DESC then src_id ASC
    let mut closed = Vec::new();
    for i in 0..240usize {
        let block = i / REV_BLOCK_SIZE;
        let sk_ts = 1000 - (i as i64) * 3;
        let sk = encode_ts_weight_key(anchor, step, Some(sk_ts), (i as u32) % 7);
        // Cluster interval ranges by block so block_min_t_start / block_max_t_end skip blocks
        let (t_start, t_end) = match block {
            0 => (800 - (i as i64) % 20, 880),
            1 => (500 + ((i - 64) as i64) % 30, 560),
            2 => (200 + ((i - 128) as i64) % 40, 750),
            _ => (50 + ((i - 192) as i64) % 20, 120),
        };
        closed.push(ReverseEdgeInterval {
            src_id: 5000 + i as u64,
            t_start,
            t_end,
            sort_key: sk,
        });
    }
    // Add 10 closed edges with NaT timestamp (decoded_ts == None)
    for j in 0..10u64 {
        let sk = encode_ts_weight_key(anchor, step, None, 100 + j as u32);
        closed.push(ReverseEdgeInterval {
            src_id: 9000 + j,
            t_start: 100 + (j as i64) * 20,
            t_end: 400 + (j as i64) * 20,
            sort_key: sk,
        });
    }
    // Add tie-break test cases between open and closed
    let tie_sk = encode_ts_weight_key(anchor, step, Some(600), 5);
    closed.push(ReverseEdgeInterval {
        src_id: 40,
        t_start: 300,
        t_end: 700,
        sort_key: tie_sk,
    });
    closed.push(ReverseEdgeInterval {
        src_id: 80,
        t_start: 300,
        t_end: 700,
        sort_key: tie_sk,
    });
    closed.sort_by_key(|e| (Reverse(e.sort_key), Reverse(e.t_start), e.src_id));

    let mut open = vec![
        // Same sort_key & t_start as closed ties, src_id 60 lands right between 40 and 80
        ReverseEdgeInterval {
            src_id: 60,
            t_start: 300,
            t_end: i64::MAX,
            sort_key: tie_sk,
        },
        // Same sort_key, higher t_start -> must appear BEFORE closed (t_start=300)
        ReverseEdgeInterval {
            src_id: 99,
            t_start: 350,
            t_end: i64::MAX,
            sort_key: tie_sk,
        },
        // Higher sort_key timestamp than t_start (should be filtered out when tau < sk_ts!)
        ReverseEdgeInterval {
            src_id: 11,
            t_start: 100,
            t_end: i64::MAX,
            sort_key: encode_ts_weight_key(anchor, step, Some(900), 1),
        },
        // Lower sort_key timestamp than t_start (should be filtered out when tau < t_start!)
        ReverseEdgeInterval {
            src_id: 12,
            t_start: 700,
            t_end: i64::MAX,
            sort_key: encode_ts_weight_key(anchor, step, Some(200), 1),
        },
        // NaT sort_key on open edge
        ReverseEdgeInterval {
            src_id: 13,
            t_start: 50,
            t_end: i64::MAX,
            sort_key: encode_ts_weight_key(anchor, step, None, 50),
        },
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

    // Test EVERY tau in 0..=1100 (step 3 + key boundaries) with decoder AND without decoder!
    let mut taus: Vec<i64> = (0..=1100).collect();
    taus.push(i64::MIN);
    taus.push(i64::MAX);
    for tau in taus {
        // With decoder
        let mut got_dec = Vec::new();
        reader
            .reverse_visit_at(2, tau, Some(&decoder), None, |src, sk| {
                got_dec.push((src, sk));
                Ok(true)
            })
            .unwrap();
        let want_dec = brute_force_reverse(&open, &closed, true, tau, Some(&decoder));
        assert_eq!(got_dec, want_dec, "decoder mismatch at tau={tau}");

        // Without decoder (should not filter by decoded_ts, only by [t_start, t_end))
        if tau % 17 == 0 || tau == i64::MIN || tau == i64::MAX {
            let mut got_no_dec = Vec::new();
            reader
                .reverse_visit_at(2, tau, None, None, |src, sk| {
                    got_no_dec.push((src, sk));
                    Ok(true)
                })
                .unwrap();
            let want_no_dec = brute_force_reverse(&open, &closed, true, tau, None);
            assert_eq!(got_no_dec, want_no_dec, "no-decoder mismatch at tau={tau}");
        }
    }

    // Verify exact 2-way merge tie ordering at tau = 650 for tie_sk entries
    let mut tie_ids = Vec::new();
    reader
        .reverse_visit_at(2, 650, Some(&decoder), None, |src, sk| {
            if sk == tie_sk {
                tie_ids.push(src);
            }
            Ok(true)
        })
        .unwrap();
    assert_eq!(tie_ids, vec![99, 40, 60, 80]);
}

#[test]
fn writers_reject_invalid_inputs() {
    let dir = tempfile::tempdir().unwrap();

    // Forward validation
    let fwd_dir = dir.path().join("fwd_bad");
    let mut fw = ForwardShardWriter::create(&fwd_dir, 0, 10, true).unwrap();
    fw.push(&ForwardEdgeEntry {
        local: 3,
        times: vec![10, 20],
        dsts: vec![1, 2],
        sort_keys: vec![100, 200],
    })
    .unwrap();
    // Repeated / descending / out-of-range local
    for bad_local in [3, 2, 10] {
        assert!(fw
            .push(&ForwardEdgeEntry {
                local: bad_local,
                times: vec![10],
                dsts: vec![1],
                sort_keys: vec![100],
            })
            .is_err());
    }
    // Empty times
    assert!(fw
        .push(&ForwardEdgeEntry {
            local: 4,
            times: vec![],
            dsts: vec![],
            sort_keys: vec![],
        })
        .is_err());
    // Mismatched dsts len
    assert!(fw
        .push(&ForwardEdgeEntry {
            local: 4,
            times: vec![10, 20],
            dsts: vec![1],
            sort_keys: vec![100, 200],
        })
        .is_err());
    // Mismatched sort_keys len
    assert!(fw
        .push(&ForwardEdgeEntry {
            local: 4,
            times: vec![10, 20],
            dsts: vec![1, 2],
            sort_keys: vec![100],
        })
        .is_err());
    // Non-strictly-ascending times
    assert!(fw
        .push(&ForwardEdgeEntry {
            local: 4,
            times: vec![20, 20],
            dsts: vec![1, 2],
            sort_keys: vec![100, 200],
        })
        .is_err());
    assert!(fw
        .push(&ForwardEdgeEntry {
            local: 4,
            times: vec![30, 20],
            dsts: vec![1, 2],
            sort_keys: vec![100, 200],
        })
        .is_err());

    // Forward without sort_key rejects non-empty sort_keys
    let mut fw_no_sk = ForwardShardWriter::create(&dir.path().join("fwd_no_sk"), 0, 10, false).unwrap();
    assert!(fw_no_sk
        .push(&ForwardEdgeEntry {
            local: 0,
            times: vec![10],
            dsts: vec![1],
            sort_keys: vec![99],
        })
        .is_err());

    // Reverse validation
    let mut rw = ReverseShardWriter::create(&dir.path().join("rev_bad"), 0, 10, true).unwrap();
    // Empty open & closed
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![],
        })
        .is_err());
    // Open with t_end != i64::MAX
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![ReverseEdgeInterval {
                src_id: 1,
                t_start: 10,
                t_end: 20,
                sort_key: 1,
            }],
            closed: vec![],
        })
        .is_err());
    // Closed with t_end == i64::MAX
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![ReverseEdgeInterval {
                src_id: 1,
                t_start: 10,
                t_end: i64::MAX,
                sort_key: 1,
            }],
        })
        .is_err());
    // Closed with t_start >= t_end
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![ReverseEdgeInterval {
                src_id: 1,
                t_start: 20,
                t_end: 20,
                sort_key: 1,
            }],
        })
        .is_err());
    // Unsorted open (sort_key ascending instead of descending)
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![
                ReverseEdgeInterval {
                    src_id: 1,
                    t_start: 10,
                    t_end: i64::MAX,
                    sort_key: 10,
                },
                ReverseEdgeInterval {
                    src_id: 2,
                    t_start: 10,
                    t_end: i64::MAX,
                    sort_key: 20,
                },
            ],
            closed: vec![],
        })
        .is_err());
    // Unsorted closed (src_id descending on tie)
    assert!(rw
        .push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![
                ReverseEdgeInterval {
                    src_id: 5,
                    t_start: 10,
                    t_end: 20,
                    sort_key: 10,
                },
                ReverseEdgeInterval {
                    src_id: 2,
                    t_start: 10,
                    t_end: 20,
                    sort_key: 10,
                },
            ],
        })
        .is_err());
}

#[test]
fn manifest_validation_rejects_mismatches() {
    let dir = tempfile::tempdir().unwrap();
    let meta_ok = make_metadata(Some(BUILD), "seconds", &[10], &[8], false, true);

    // Absent manifest returns empty map
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok)
        .unwrap()
        .is_empty());

    let edges_root = dir.path().join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);
    let fwd_dir = relation_shard_dir(&edges_root, "Orders_user_id_Users", 0);
    let mut fw = ForwardShardWriter::create(&fwd_dir, 0, 10, false).unwrap();
    fw.push(&ForwardEdgeEntry {
        local: 1,
        times: vec![100],
        dsts: vec![3],
        sort_keys: vec![],
    })
    .unwrap();
    let fwd_shard_meta = fw.finish().unwrap();

    let rev_dir = relation_shard_dir(&edges_root, "Users_rev_Orders_user_id", 0);
    let mut rw = ReverseShardWriter::create(&rev_dir, 0, 8, true).unwrap();
    rw.push(&ReverseEdgeEntry {
        local: 3,
        open: vec![ReverseEdgeInterval {
            src_id: 1,
            t_start: 100,
            t_end: i64::MAX,
            sort_key: 55,
        }],
        closed: vec![],
    })
    .unwrap();
    let rev_shard_meta = rw.finish().unwrap();

    let valid_manifest = EdgeVersionsManifest {
        format_version: EDGE_VERSIONS_FORMAT_VERSION,
        base_index_build_id: BUILD.to_string(),
        timestamp_unit: TimeUnit::Seconds,
        relations: BTreeMap::from([
            (
                "Orders_user_id_Users".to_string(),
                RelationEdgeVersionsMeta {
                    direction: EdgeVersionDirection::Forward,
                    src_type: "Orders".to_string(),
                    dst_type: "Users".to_string(),
                    has_sort_key: false,
                    shards: vec![fwd_shard_meta],
                },
            ),
            (
                "Users_rev_Orders_user_id".to_string(),
                RelationEdgeVersionsMeta {
                    direction: EdgeVersionDirection::Reverse,
                    src_type: "Users".to_string(),
                    dst_type: "Orders".to_string(),
                    has_sort_key: true,
                    shards: vec![rev_shard_meta],
                },
            ),
        ]),
    };
    write_edge_manifest(&edges_root, &valid_manifest).unwrap();

    // Valid load succeeds
    let loaded = EdgeVersions::load_all(dir.path(), &meta_ok).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded["Orders_user_id_Users"].src_type(), "Orders");
    assert_eq!(loaded["Orders_user_id_Users"].dst_type(), "Users");
    assert_eq!(
        loaded["Orders_user_id_Users"].direction(),
        EdgeVersionDirection::Forward
    );
    assert!(!loaded["Orders_user_id_Users"].has_sort_key());
    assert_eq!(
        loaded["Orders_user_id_Users"]
            .shard(0)
            .unwrap()
            .forward_at(1, 100)
            .unwrap(),
        Some((3, 0))
    );

    // Mismatched build_id / None build_id / mismatched timestamp_unit
    assert!(EdgeVersions::load_all(
        dir.path(),
        &make_metadata(Some("other-build"), "seconds", &[10], &[8], false, true)
    )
    .is_err());
    assert!(EdgeVersions::load_all(
        dir.path(),
        &make_metadata(None, "seconds", &[10], &[8], false, true)
    )
    .is_err());
    assert!(EdgeVersions::load_all(
        dir.path(),
        &make_metadata(Some(BUILD), "milliseconds", &[10], &[8], false, true)
    )
    .is_err());

    // Mismatched has_sort_key vs metadata dest_sort_key_bits
    assert!(EdgeVersions::load_all(
        dir.path(),
        &make_metadata(Some(BUILD), "seconds", &[10], &[8], true, true)
    )
    .is_err());

    // Wrong shard node count
    assert!(EdgeVersions::load_all(
        dir.path(),
        &make_metadata(Some(BUILD), "seconds", &[11], &[8], false, true)
    )
    .is_err());

    // Wrong format_version
    let mut bad_ver = valid_manifest.clone();
    bad_ver.format_version = 2;
    write_edge_manifest(&edges_root, &bad_ver).unwrap();
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok).is_err());

    // Unknown relation name
    let mut unknown_rel = valid_manifest.clone();
    unknown_rel.relations.insert(
        "NonExistent_rel".to_string(),
        RelationEdgeVersionsMeta {
            direction: EdgeVersionDirection::Forward,
            src_type: "Orders".to_string(),
            dst_type: "Users".to_string(),
            has_sort_key: false,
            shards: vec![],
        },
    );
    write_edge_manifest(&edges_root, &unknown_rel).unwrap();
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok).is_err());

    // Wrong src_type
    let mut wrong_src = valid_manifest.clone();
    wrong_src
        .relations
        .get_mut("Orders_user_id_Users")
        .unwrap()
        .src_type = "Users".to_string();
    write_edge_manifest(&edges_root, &wrong_src).unwrap();
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok).is_err());

    // Wrong dst_type
    let mut wrong_dst = valid_manifest.clone();
    wrong_dst
        .relations
        .get_mut("Orders_user_id_Users")
        .unwrap()
        .dst_type = "Orders".to_string();
    write_edge_manifest(&edges_root, &wrong_dst).unwrap();
    assert!(EdgeVersions::load_all(dir.path(), &meta_ok).is_err());

    // Restore valid manifest, then corrupt shard files and check open errors
    write_edge_manifest(&edges_root, &valid_manifest).unwrap();
    let bits_path = fwd_dir.join("has_edges.bin");
    let orig_bits = fs::read(&bits_path).unwrap();
    fs::write(&bits_path, [orig_bits.clone(), vec![0]].concat()).unwrap();
    assert!(ShardEdgeVersions::open(&fwd_dir, &fwd_shard_meta, EdgeVersionDirection::Forward, false).is_err());
    fs::write(&bits_path, &orig_bits).unwrap();

    let offsets_path = fwd_dir.join("offsets.bin");
    let orig_offsets = fs::read(&offsets_path).unwrap();
    let bad_offsets = [8u64.to_le_bytes(), 8u64.to_le_bytes()].concat();
    fs::write(&offsets_path, bad_offsets).unwrap();
    assert!(ShardEdgeVersions::open(&fwd_dir, &fwd_shard_meta, EdgeVersionDirection::Forward, false).is_err());
    fs::write(&offsets_path, &orig_offsets).unwrap();
}

#[test]
fn atomic_publish_with_staging_and_graph_reader_integration() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source_root = dir.path().join("src");
    let index_root = dir.path().join("index");
    fs::create_dir_all(&source_root)?;

    // Build a minimal real diskgraph index so we can exercise GraphIndexReader::open end-to-end
    fs::create_dir_all(source_root.join("fwd"))?;
    fs::create_dir_all(source_root.join("rev"))?;

    let metadata = DatasetMetadata {
        dataset_name: "atomic_test".to_string(),
        node_types: vec![
            NodeTypeMetadata {
                name: "Orders".to_string(),
                max_id: 5,
                has_node_data: false,
                node_data_compression: None,
                primary_key_map: None,
                create_time_col: None,
                end_time_col: None,
                shards: vec![NodeShardMetadata {
                    min_id: 0,
                    max_id: 5,
                    node_data_paths: None,
                }],
            },
            NodeTypeMetadata {
                name: "Users".to_string(),
                max_id: 3,
                has_node_data: false,
                node_data_compression: None,
                primary_key_map: None,
                create_time_col: None,
                end_time_col: None,
                shards: vec![NodeShardMetadata {
                    min_id: 0,
                    max_id: 3,
                    node_data_paths: None,
                }],
            },
        ],
        edge_relations: vec![
            EdgeRelationMetadata {
                name: "Orders_user_id_Users".to_string(),
                src_type: "Orders".to_string(),
                dst_type: "Users".to_string(),
                shards: vec![diskgraph_core::metadata::EdgeShardMetadata {
                    path: "fwd".to_string(),
                    src_min_id: 0,
                    src_max_id: 5,
                }],
                dest_sort_key_bits: None,
                dest_sort_key: None,
                format: EdgeStorageFormat::Binary,
                reverse_of: None,
            },
            EdgeRelationMetadata {
                name: "Users_rev_Orders_user_id".to_string(),
                src_type: "Users".to_string(),
                dst_type: "Orders".to_string(),
                shards: vec![diskgraph_core::metadata::EdgeShardMetadata {
                    path: "rev".to_string(),
                    src_min_id: 0,
                    src_max_id: 3,
                }],
                dest_sort_key_bits: None,
                dest_sort_key: None,
                format: EdgeStorageFormat::Binary,
                reverse_of: Some("Orders_user_id_Users".to_string()),
            },
        ],
        timestamp_unit: TimeUnit::Seconds,
        index_build_id: Some(BUILD.to_string()),
        parent_index_build_id: None,
    };

    let builder = GraphIndexBuilder::from_metadata(
        metadata.clone(),
        GraphDataSource::Local { root: source_root },
        &index_root,
    );
    builder.build(None)?;

    // Helper rowpack encoder/decoder for v2 cell-delta node versions
    let ctx = RowPackContext {
        version: 3,
        columns: vec![
            ColumnContext {
                name: "id".to_string(),
                logical_type: IngestedType::Int64,
                encoding: ColumnEncoding::Int {
                    signed: true,
                    varint: true,
                    bits: 64,
                },
            },
            ColumnContext {
                name: "tier".to_string(),
                logical_type: IngestedType::String,
                encoding: ColumnEncoding::String {
                    encoding: StringEncoding::Dict {
                        values: vec![b"latest".to_vec()],
                    },
                },
            },
        ],
        estimated_row_bytes: 0,
    };
    let encoder = RowPackEncoder::new(ctx.clone())?;
    let decoder = RowPackDecoder::new(ctx)?;
    let encode_user_row = |tier: &str| -> Vec<u8> {
        let mut scratch = RowPackScratch::new(encoder.context());
        let mut row = Vec::new();
        encoder
            .encode_row_into(
                &[ValueRef::Int64(1), ValueRef::String(tier)],
                &mut row,
                &mut scratch,
            )
            .unwrap();
        row
    };
    let base_user_row = encode_user_row("latest");

    // Helper to atomically publish both node versions and edge versions
    let publish = |tier: &str, dst_at_100: u64| -> Result<()> {
        let old_row = encode_user_row(tier);
        let mut cells: Vec<CellRef<'_>> = Vec::new();
        decoder.row_cells(&old_row, &[1], &mut cells)?;
        let changes = [(0usize, cells[0])];
        let mut batch = EntryBatch::default();
        batch.push(&decoder, 1, &[50], &[(1, &changes)])?;

        let tables = BTreeMap::from([(
            "Users".to_string(),
            TableVersionsInput {
                changed_columns: vec!["tier".to_string()],
                shards: vec![ShardVersionsInput {
                    shard: 0,
                    nodes: 4,
                    batches: vec![batch],
                }],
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
                let fwd_dir = relation_shard_dir(&edges_root, "Orders_user_id_Users", 0);
                let mut fw = ForwardShardWriter::create(&fwd_dir, 0, 6, false)?;
                fw.push(&ForwardEdgeEntry {
                    local: 2,
                    times: vec![100],
                    dsts: vec![dst_at_100],
                    sort_keys: vec![],
                })?;
                let fwd_meta = fw.finish()?;

                let rev_dir = relation_shard_dir(&edges_root, "Users_rev_Orders_user_id", 0);
                let mut rw = ReverseShardWriter::create(&rev_dir, 0, 4, false)?;
                rw.push(&ReverseEdgeEntry {
                    local: dst_at_100,
                    open: vec![ReverseEdgeInterval {
                        src_id: 2,
                        t_start: 100,
                        t_end: i64::MAX,
                        sort_key: 0,
                    }],
                    closed: vec![],
                })?;
                let rev_meta = rw.finish()?;

                let manifest = EdgeVersionsManifest {
                    format_version: EDGE_VERSIONS_FORMAT_VERSION,
                    base_index_build_id: BUILD.to_string(),
                    timestamp_unit: TimeUnit::Seconds,
                    relations: BTreeMap::from([
                        (
                            "Orders_user_id_Users".to_string(),
                            RelationEdgeVersionsMeta {
                                direction: EdgeVersionDirection::Forward,
                                src_type: "Orders".to_string(),
                                dst_type: "Users".to_string(),
                                has_sort_key: false,
                                shards: vec![fwd_meta],
                            },
                        ),
                        (
                            "Users_rev_Orders_user_id".to_string(),
                            RelationEdgeVersionsMeta {
                                direction: EdgeVersionDirection::Reverse,
                                src_type: "Users".to_string(),
                                dst_type: "Orders".to_string(),
                                has_sort_key: false,
                                shards: vec![rev_meta],
                            },
                        ),
                    ]),
                };
                write_edge_manifest(&edges_root, &manifest)?;
                Ok(())
            },
        )?;
        Ok(())
    };

    // Publish generation 1
    publish("v1", 1)?;
    let meta_path = index_root.join("index_metadata.json");
    let reader1 = GraphIndexReader::open(&meta_path, &index_root)?;
    assert!(reader1.has_versions());
    assert!(reader1.has_edge_versions());
    assert_eq!(reader1.all_edge_versions().len(), 2);
    assert_eq!(
        reader1
            .edge_versions("Orders_user_id_Users")
            .unwrap()
            .shard(0)
            .unwrap()
            .forward_at(2, 150)?,
        Some((1, 0))
    );
    let orders_tbl = reader1.table("Orders").unwrap();
    assert!(!orders_tbl.has_versions()); // no node versions on Orders
    assert!(orders_tbl.has_edge_versions());
    assert_eq!(
        orders_tbl
            .edge_versions_for_relation(0)
            .unwrap()
            .shard(0)
            .unwrap()
            .forward_at(2, 150)?,
        Some((1, 0))
    );
    let users_tbl = reader1.table("Users").unwrap();
    assert!(users_tbl.has_versions());
    assert!(users_tbl.has_edge_versions());
    let mut out = Vec::new();
    assert_eq!(
        users_tbl
            .shard_versions(0)
            .unwrap()
            .row(&decoder, 1, 1, &base_user_row, &mut out)?,
        encode_user_row("v1")
    );

    // Publish generation 2 (atomic RENAME_EXCHANGE replaces both node versions & _edges)
    publish("v2", 3)?;
    let node_vers = TableVersions::load_all(&index_root, &metadata)?;
    out.clear();
    assert_eq!(
        node_vers["Users"]
            .shard(0)
            .unwrap()
            .row(&decoder, 1, 1, &base_user_row, &mut out)?,
        encode_user_row("v2")
    );

    let reader2 = GraphIndexReader::open(&meta_path, &index_root)?;
    assert_eq!(
        reader2
            .edge_versions("Orders_user_id_Users")
            .unwrap()
            .shard(0)
            .unwrap()
            .forward_at(2, 150)?,
        Some((3, 0))
    );
    let mut rev_seen = Vec::new();
    reader2
        .edge_versions("Users_rev_Orders_user_id")
        .unwrap()
        .shard(0)
        .unwrap()
        .reverse_visit_at(3, 150, None, None, |src, sk| {
            rev_seen.push((src, sk));
            Ok(true)
        })?;
    assert_eq!(rev_seen, vec![(2, 0)]);

    // Ensure no leftover staging directories in index_root
    let entries = dir_names(&index_root);
    assert!(
        entries.iter().all(|name| !name.starts_with(".versions-")),
        "unexpected staging dirs left behind: {entries:?}"
    );

    // open_subset must load edge versions only for relations whose src_type is in the subset
    let subset = HashSet::from(["Orders".to_string()]);
    let subset_reader = GraphIndexReader::open_subset(&meta_path, &index_root, &subset)?;
    assert!(subset_reader.has_edge_versions());
    assert!(subset_reader.edge_versions("Orders_user_id_Users").is_some());
    assert!(subset_reader
        .edge_versions("Users_rev_Orders_user_id")
        .is_none());
    assert!(subset_reader.table("Orders").unwrap().has_edge_versions());

    // open_subset_without_versions must skip loading edge versions as well
    let no_ver_reader =
        GraphIndexReader::open_subset_without_versions(&meta_path, &index_root, &subset)?;
    assert!(!no_ver_reader.has_versions());
    assert!(!no_ver_reader.has_edge_versions());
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
