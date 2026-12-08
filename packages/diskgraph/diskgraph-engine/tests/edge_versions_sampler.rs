// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use diskgraph_core::dataset::DatasetId;
use diskgraph_core::metadata::{
    DatasetMetadata, EdgeRelationMetadata, EdgeShardMetadata, EdgeStorageFormat,
    NodeDataCompression, NodeShardMetadata, NodeTypeMetadata,
};
use diskgraph_core::sampling::{
    AbsentKeyPolicy, BatchSamplingRequest, FanoutSpec, LayerSpec, SamplingFlags, SamplingMode,
    SamplingPlan,
};
use diskgraph_core::time::TimeUnit;
use diskgraph_engine::engine::{DiskGraphEngine, NodeRangeSeed, PseudoTimeFilter};
use diskgraph_engine::errors::EngineError;
use diskgraph_engine::output::InMemoryOutput;
use diskgraph_engine::state::SamplingState;
use diskgraph_index::builder::compute_relation_layouts;
use diskgraph_index::edge_versions::{
    relation_shard_dir, write_edge_manifest, EdgeVersionDirection, EdgeVersionsManifest,
    ForwardEdgeEntry, ForwardShardWriter, RelationEdgeVersionsMeta, ReverseEdgeEntry,
    ReverseEdgeInterval, ReverseShardWriter, EDGE_VERSIONS_DIR, EDGE_VERSIONS_FORMAT_VERSION,
    NULL_DST,
};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::layout::{
    OffsetFileHeader, RelationLayout, EDGES_FILENAME, OFFSETS_FILENAME,
};
use diskgraph_index::versions::VERSIONS_DIR;
use diskgraph_rowpack::{
    IngestedType, RowPackColumn, RowPackConfig, RowPackContextBuilder, RowPackEncoder,
    RowPackScratch, ValueRef,
};
use tempfile::TempDir;

const BUILD_ID: &str = "edge-versions-test-build";

fn build_rowpack(root: &Path, table_name: &str, ids: &[i64]) -> (String, Vec<Vec<u8>>) {
    let cols = vec![RowPackColumn {
        name: "id".into(),
        logical_type: IngestedType::Int64,
        fixed_len: None,
        precision: None,
        scale: None,
    }];
    let mut ctx_builder = RowPackContextBuilder::new(cols, RowPackConfig::default());
    for &id in ids {
        ctx_builder.observe_row(&[ValueRef::Int64(id)]).unwrap();
    }
    let ctx = ctx_builder.finish().unwrap();
    let ctx_rel = format!("ctx/{table_name}.ctx");
    let ctx_path = root.join(&ctx_rel);
    fs::create_dir_all(ctx_path.parent().unwrap()).unwrap();
    fs::write(&ctx_path, ctx.to_bytes().unwrap()).unwrap();

    let encoder = RowPackEncoder::new(ctx.clone()).unwrap();
    let mut scratch = RowPackScratch::new(&ctx);
    let rows = ids
        .iter()
        .map(|&id| {
            let mut row = Vec::new();
            encoder
                .encode_row_into(&[ValueRef::Int64(id)], &mut row, &mut scratch)
                .unwrap();
            row
        })
        .collect();
    (ctx_rel, rows)
}

fn write_shard(
    dir: &Path,
    layouts: &[RelationLayout],
    per_node_edges: &[Vec<Vec<(u64, u64)>>],
    node_rows: &[Vec<u8>],
) {
    fs::create_dir_all(dir).unwrap();
    assert_eq!(per_node_edges.len(), node_rows.len());

    let mut edges_file = File::create(dir.join(EDGES_FILENAME)).unwrap();
    let mut lens = Vec::with_capacity(node_rows.len());

    for (node_rels, row) in per_node_edges.iter().zip(node_rows) {
        assert_eq!(node_rels.len(), layouts.len());
        let mut record = Vec::new();
        for edges in node_rels {
            assert!(edges.len() < 128);
            record.push(edges.len() as u8);
        }
        record.extend_from_slice(&(row.len() as u16).to_le_bytes());
        for (layout, edges) in layouts.iter().zip(node_rels) {
            for &(dst, sort_key) in edges {
                let packed = (dst as u128) | ((sort_key as u128) << layout.dst_bits);
                record.extend_from_slice(&packed.to_le_bytes()[..layout.entry_bytes]);
            }
        }
        record.extend_from_slice(row);
        edges_file.write_all(&record).unwrap();
        lens.push(record.len() as u64);
    }
    edges_file.flush().unwrap();

    let num_nodes = node_rows.len() as u64;
    let header = OffsetFileHeader::new(num_nodes, num_nodes + 1);
    let mut offsets = bincode::serialize(&header).unwrap();
    if num_nodes > 0 {
        offsets.extend_from_slice(&((num_nodes + 1) as u16).to_le_bytes());
        offsets.extend_from_slice(&0u64.to_le_bytes());
        for &len in &lens {
            offsets.extend_from_slice(&(len as u16).to_le_bytes());
        }
    }
    fs::write(dir.join(OFFSETS_FILENAME), offsets).unwrap();
}

fn flags(fused: bool) -> SamplingFlags {
    SamplingFlags {
        replace: false,
        directed: true,
        disjoint: true,
        return_edge_id: false,
        adaptive: false,
        fused_feature_fetching: fused,
        swap_edge_direction: false,
    }
}

struct EdgeVersionsFixture {
    _dir: TempDir,
    root: std::path::PathBuf,
    reader: Arc<GraphIndexReader>,
    engine: DiskGraphEngine,
}

impl EdgeVersionsFixture {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let root = dir.path().to_path_buf();

        let (orders_ctx, order_rows) = build_rowpack(&root, "orders", &[10, 11, 12]);
        let (users_ctx, user_rows) = build_rowpack(&root, "users", &[20, 21, 22]);
        let (regions_ctx, region_rows) = build_rowpack(&root, "regions", &[30, 31]);

        let node_types = vec![
            NodeTypeMetadata {
                name: "orders".into(),
                max_id: 2,
                shards: vec![
                    // Empty shard 0 exercises engine shard compaction!
                    NodeShardMetadata {
                        min_id: 1,
                        max_id: 0,
                        node_data_paths: None,
                    },
                    NodeShardMetadata {
                        min_id: 0,
                        max_id: 2,
                        node_data_paths: None,
                    },
                ],
                has_node_data: true,
                node_data_compression: Some(NodeDataCompression {
                    codec: "rowpack".into(),
                    context_path: orders_ctx,
                }),
                primary_key_map: None,
                create_time_col: None,
                end_time_col: None,
            },
            NodeTypeMetadata {
                name: "users".into(),
                max_id: 2,
                shards: vec![NodeShardMetadata {
                    min_id: 0,
                    max_id: 2,
                    node_data_paths: None,
                }],
                has_node_data: true,
                node_data_compression: Some(NodeDataCompression {
                    codec: "rowpack".into(),
                    context_path: users_ctx,
                }),
                primary_key_map: None,
                create_time_col: None,
                end_time_col: None,
            },
            NodeTypeMetadata {
                name: "regions".into(),
                max_id: 1,
                shards: vec![NodeShardMetadata {
                    min_id: 0,
                    max_id: 1,
                    node_data_paths: None,
                }],
                has_node_data: true,
                node_data_compression: Some(NodeDataCompression {
                    codec: "rowpack".into(),
                    context_path: regions_ctx,
                }),
                primary_key_map: None,
                create_time_col: None,
                end_time_col: None,
            },
        ];

        let edge_relations = vec![
            EdgeRelationMetadata {
                name: "orders_to_users".into(),
                src_type: "orders".into(),
                dst_type: "users".into(),
                dest_sort_key_bits: None,
                dest_sort_key: None,
                format: EdgeStorageFormat::Binary,
                shards: vec![
                    EdgeShardMetadata {
                        path: String::new(),
                        src_min_id: 1,
                        src_max_id: 0,
                    },
                    EdgeShardMetadata {
                        path: String::new(),
                        src_min_id: 0,
                        src_max_id: 2,
                    },
                ],
                reverse_of: Some("users_to_orders".into()),
            },
            EdgeRelationMetadata {
                name: "users_to_orders".into(),
                src_type: "users".into(),
                dst_type: "orders".into(),
                dest_sort_key_bits: None,
                dest_sort_key: None,
                format: EdgeStorageFormat::Binary,
                shards: vec![EdgeShardMetadata {
                    path: String::new(),
                    src_min_id: 0,
                    src_max_id: 2,
                }],
                reverse_of: Some("orders_to_users".into()),
            },
            EdgeRelationMetadata {
                name: "users_to_regions".into(),
                src_type: "users".into(),
                dst_type: "regions".into(),
                dest_sort_key_bits: None,
                dest_sort_key: None,
                format: EdgeStorageFormat::Binary,
                shards: vec![EdgeShardMetadata {
                    path: String::new(),
                    src_min_id: 0,
                    src_max_id: 2,
                }],
                reverse_of: None,
            },
        ];

        let metadata = DatasetMetadata {
            dataset_name: "edge_versions_sampler".into(),
            index_build_id: Some(BUILD_ID.into()),
            parent_index_build_id: None,
            node_types: node_types.clone(),
            edge_relations: edge_relations.clone(),
            timestamp_unit: TimeUnit::Seconds,
        };
        fs::write(
            root.join("index_metadata.json"),
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();

        // Write orders shards (shard 0 empty, shard 1 has 3 nodes):
        //   order 0: base CSR empty (NULL_DST at latest)
        //   order 1: base CSR -> user 2
        //   order 2: base CSR -> user 1 (unmutated, NOT in sidecar)
        let orders_rels: Vec<_> = edge_relations
            .iter()
            .filter(|r| r.src_type == "orders")
            .cloned()
            .collect();
        let orders_layouts = compute_relation_layouts(&orders_rels, &node_types).unwrap();
        write_shard(
            &root.join("nodes/orders/shard-00000"),
            &orders_layouts,
            &[],
            &[],
        );
        write_shard(
            &root.join("nodes/orders/shard-00001"),
            &orders_layouts,
            &[
                vec![vec![]],
                vec![vec![(2, 0)]],
                vec![vec![(1, 0)]],
            ],
            &order_rows,
        );

        // Write users shard 0:
        //   rel 0 (users_to_orders):
        //     user 0: base CSR empty (touched dst with 0 latest edges!)
        //     user 1: base CSR -> order 2
        //     user 2: base CSR -> order 1
        //   rel 1 (users_to_regions, static):
        //     user 0 -> region 0, user 1 -> region 1, user 2 -> region 1
        let users_rels: Vec<_> = edge_relations
            .iter()
            .filter(|r| r.src_type == "users")
            .cloned()
            .collect();
        let users_layouts = compute_relation_layouts(&users_rels, &node_types).unwrap();
        write_shard(
            &root.join("nodes/users/shard-00000"),
            &users_layouts,
            &[
                vec![vec![], vec![(0, 0)]],
                vec![vec![(2, 0)], vec![(1, 0)]],
                vec![vec![(1, 0)], vec![(1, 0)]],
            ],
            &user_rows,
        );

        // Write regions shard 0 (no outgoing edges)
        let regions_layouts = compute_relation_layouts(&[], &node_types).unwrap();
        write_shard(
            &root.join("nodes/regions/shard-00000"),
            &regions_layouts,
            &[vec![], vec![]],
            &region_rows,
        );

        // Write edge-versions sidecar:
        let edges_root = root.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);

        // Forward sidecar on orders shard 1 (orders shard 0 is empty, not written).
        let fwd_dir = relation_shard_dir(&edges_root, "orders_to_users", 1);
        let mut fwd = ForwardShardWriter::create(&fwd_dir, 1, 3, false).unwrap();
        fwd.push(&ForwardEdgeEntry {
            local: 0,
            times: vec![100, 200, 300],
            dsts: vec![0, 1, NULL_DST],
            sort_keys: vec![],
        })
        .unwrap();
        fwd.push(&ForwardEdgeEntry {
            local: 1,
            times: vec![100, 250],
            dsts: vec![0, 2],
            sort_keys: vec![],
        })
        .unwrap();
        // local 2 intentionally omitted from sidecar -> must fall through to base CSR!
        let fwd_shard_meta = fwd.finish().unwrap();

        // Reverse sidecar on users shard 0:
        let rev_dir = relation_shard_dir(&edges_root, "users_to_orders", 0);
        let mut rev = ReverseShardWriter::create(&rev_dir, 0, 3, false).unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![
                ReverseEdgeInterval {
                    src_id: 0,
                    t_start: 100,
                    t_end: 200,
                    sort_key: 0,
                },
                ReverseEdgeInterval {
                    src_id: 1,
                    t_start: 100,
                    t_end: 250,
                    sort_key: 0,
                },
            ],
        })
        .unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 1,
            open: vec![ReverseEdgeInterval {
                src_id: 2,
                t_start: 0,
                t_end: i64::MAX,
                sort_key: 0,
            }],
            closed: vec![ReverseEdgeInterval {
                src_id: 0,
                t_start: 200,
                t_end: 300,
                sort_key: 0,
            }],
        })
        .unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 2,
            open: vec![ReverseEdgeInterval {
                src_id: 1,
                t_start: 250,
                t_end: i64::MAX,
                sort_key: 0,
            }],
            closed: vec![],
        })
        .unwrap();
        let rev_shard_meta = rev.finish().unwrap();

        let mut relations = BTreeMap::new();
        relations.insert(
            "orders_to_users".into(),
            RelationEdgeVersionsMeta {
                direction: EdgeVersionDirection::Forward,
                src_type: "orders".into(),
                dst_type: "users".into(),
                has_sort_key: false,
                shards: vec![fwd_shard_meta],
            },
        );
        relations.insert(
            "users_to_orders".into(),
            RelationEdgeVersionsMeta {
                direction: EdgeVersionDirection::Reverse,
                src_type: "users".into(),
                dst_type: "orders".into(),
                has_sort_key: false,
                shards: vec![rev_shard_meta],
            },
        );
        write_edge_manifest(
            &edges_root,
            &EdgeVersionsManifest {
                format_version: EDGE_VERSIONS_FORMAT_VERSION,
                base_index_build_id: BUILD_ID.into(),
                timestamp_unit: TimeUnit::Seconds,
                relations,
            },
        )
        .unwrap();

        let reader = Arc::new(
            GraphIndexReader::open(&root.join("index_metadata.json"), &root).unwrap(),
        );
        let engine = DiskGraphEngine::from_reader(Arc::clone(&reader), Some(7), Some(2)).unwrap();
        Self {
            _dir: dir,
            root,
            reader,
            engine,
        }
    }

    fn tmr_spec(fanout: u32) -> FanoutSpec {
        FanoutSpec {
            fanout,
            mode: SamplingMode::TemporalMostRecent,
            absent_key_policy: AbsentKeyPolicy::UniformFallback,
        }
    }

    fn sample_neighbors(
        &self,
        seed_type: &str,
        seed_id: u64,
        tau: Option<i64>,
        rel_name: &str,
        fanout: u32,
        fused: bool,
    ) -> Result<Vec<u64>, EngineError> {
        let mut fanouts = HashMap::new();
        fanouts.insert(rel_name.to_string(), Self::tmr_spec(fanout));
        let plan = SamplingPlan {
            layers: vec![LayerSpec {
                fanouts,
                default_fanout: None,
            }],
        };
        let req = BatchSamplingRequest {
            dataset_id: DatasetId::nil(),
            seed_nodes: HashMap::from([(seed_type.to_string(), vec![seed_id])]),
            seed_timestamps: tau.map(|t| HashMap::from([(seed_type.to_string(), vec![t])])),
            seed_timestamp_unit: TimeUnit::Seconds,
            plan,
            flags: flags(fused),
        };
        let mut state = SamplingState::default();
        let mut output = InMemoryOutput::default();
        self.engine.sample(&req, &mut state, &mut output)?;

        let rel_id = self.engine.rel_name_to_id[rel_name];
        let dst_type_id = self.engine.relation_info[rel_id];
        let mut dsts: Vec<u64> = output
            .edges
            .iter()
            .filter(|&&(_, e_rel_id, _, _)| e_rel_id as usize == rel_id)
            .map(|&(_, _, _, dst_local_id)| {
                state.type_states[&dst_type_id].nodes[dst_local_id as usize].global_id
            })
            .collect();
        dsts.sort_unstable();
        Ok(dsts)
    }
}

#[test]
fn forward_and_reverse_mutable_fk_fused_and_non_fused() {
    let fx = EdgeVersionsFixture::new();

    for fused in [true, false] {
        // Forward: order 0 has empty base CSR (NULL_DST at latest) and 3 transitions.
        for &(tau, ref expected) in &[
            (50, vec![]),
            (100, vec![0]),
            (150, vec![0]),
            (200, vec![1]),
            (250, vec![1]),
            (300, vec![]),
            (500, vec![]),
        ] {
            let got = fx
                .sample_neighbors("orders", 0, Some(tau), "orders_to_users", 4, fused)
                .unwrap();
            assert_eq!(&got, expected, "order 0 forward tau={tau} fused={fused}");
        }

        // Forward: order 1 transitions 0 -> 2 at t=250.
        for &(tau, ref expected) in &[
            (50, vec![]),
            (100, vec![0]),
            (200, vec![0]),
            (250, vec![2]),
            (500, vec![2]),
        ] {
            let got = fx
                .sample_neighbors("orders", 1, Some(tau), "orders_to_users", 4, fused)
                .unwrap();
            assert_eq!(&got, expected, "order 1 forward tau={tau} fused={fused}");
        }

        // Forward: order 2 is NOT in sidecar bitmap -> falls through to base CSR (user 1).
        for tau in [50, 200, 500] {
            let got = fx
                .sample_neighbors("orders", 2, Some(tau), "orders_to_users", 4, fused)
                .unwrap();
            assert_eq!(got, vec![1], "order 2 unmutated tau={tau} fused={fused}");
        }

        // Reverse: user 0 has empty base CSR (0 latest edges) and 2 closed intervals.
        for &(tau, ref expected) in &[
            (50, vec![]),
            (100, vec![0, 1]),
            (150, vec![0, 1]),
            (200, vec![1]),
            (250, vec![]),
            (300, vec![]),
        ] {
            let got = fx
                .sample_neighbors("users", 0, Some(tau), "users_to_orders", 4, fused)
                .unwrap();
            assert_eq!(&got, expected, "user 0 reverse tau={tau} fused={fused}");
        }

        // Reverse: user 1 has open order 2 and closed order 0 in [200, 300).
        for &(tau, ref expected) in &[
            (100, vec![2]),
            (200, vec![0, 2]),
            (250, vec![0, 2]),
            (300, vec![2]),
        ] {
            let got = fx
                .sample_neighbors("users", 1, Some(tau), "users_to_orders", 4, fused)
                .unwrap();
            assert_eq!(&got, expected, "user 1 reverse tau={tau} fused={fused}");
        }

        // Reverse: user 2 has open order 1 starting at 250.
        for &(tau, ref expected) in &[(200, vec![]), (250, vec![1]), (400, vec![1])] {
            let got = fx
                .sample_neighbors("users", 2, Some(tau), "users_to_orders", 4, fused)
                .unwrap();
            assert_eq!(&got, expected, "user 2 reverse tau={tau} fused={fused}");
        }
    }
}

#[test]
fn multi_hop_carries_root_anchor_tau_across_hops() {
    let fx = EdgeVersionsFixture::new();

    // 2-hop: users -> orders (mutable reverse) -> users (mutable forward) -> ...
    // and orders -> users (mutable forward) -> regions (static).
    let plan = SamplingPlan {
        layers: vec![
            LayerSpec {
                fanouts: HashMap::from([(
                    "orders_to_users".to_string(),
                    EdgeVersionsFixture::tmr_spec(4),
                )]),
                default_fanout: None,
            },
            LayerSpec {
                fanouts: HashMap::from([(
                    "users_to_regions".to_string(),
                    EdgeVersionsFixture::tmr_spec(4),
                )]),
                default_fanout: None,
            },
        ],
    };

    let region_type_id = fx.engine.node_type_to_id["regions"];
    for fused in [true, false] {
        // Order 0 at tau=150 -> user 0 -> region 0.
        // Order 0 at tau=220 -> user 1 -> region 1.
        // Order 0 at tau=350 -> NULL -> no regions.
        for &(tau, ref expected_regions) in &[
            (150, vec![0u64]),
            (220, vec![1u64]),
            (350, vec![]),
        ] {
            let req = BatchSamplingRequest {
                dataset_id: DatasetId::nil(),
                seed_nodes: HashMap::from([("orders".to_string(), vec![0])]),
                seed_timestamps: Some(HashMap::from([("orders".to_string(), vec![tau])])),
                seed_timestamp_unit: TimeUnit::Seconds,
                plan: plan.clone(),
                flags: flags(fused),
            };
            let mut state = SamplingState::default();
            let mut output = InMemoryOutput::default();
            fx.engine.sample(&req, &mut state, &mut output).unwrap();
            let mut got: Vec<u64> = state
                .type_states
                .get(&region_type_id)
                .map(|ts| ts.nodes.iter().map(|n| n.global_id).collect())
                .unwrap_or_default();
            got.sort_unstable();
            assert_eq!(&got, expected_regions, "tau={tau} fused={fused}");
        }
    }

    // 2-hop starting from user 0: user 0 -> orders (reverse) -> users (forward) at tau=150 vs tau=210.
    let two_hop_mutable = SamplingPlan {
        layers: vec![
            LayerSpec {
                fanouts: HashMap::from([(
                    "users_to_orders".to_string(),
                    EdgeVersionsFixture::tmr_spec(4),
                )]),
                default_fanout: None,
            },
            LayerSpec {
                fanouts: HashMap::from([(
                    "orders_to_users".to_string(),
                    EdgeVersionsFixture::tmr_spec(4),
                )]),
                default_fanout: None,
            },
        ],
    };
    let orders_type_id = fx.engine.node_type_to_id["orders"];
    let rel_fwd_id = fx.engine.rel_name_to_id["orders_to_users"];
    let users_type_id = fx.engine.node_type_to_id["users"];
    for fused in [true, false] {
        // Seed user 1 at tau=220:
        //   hop 1 (users_to_orders): order 0 and order 2
        //   hop 2 (orders_to_users at root tau=220): order 0 -> user 1, order 2 -> user 1
        let req = BatchSamplingRequest {
            dataset_id: DatasetId::nil(),
            seed_nodes: HashMap::from([("users".to_string(), vec![1])]),
            seed_timestamps: Some(HashMap::from([("users".to_string(), vec![220])])),
            seed_timestamp_unit: TimeUnit::Seconds,
            plan: two_hop_mutable.clone(),
            flags: flags(fused),
        };
        let mut state = SamplingState::default();
        let mut output = InMemoryOutput::default();
        fx.engine.sample(&req, &mut state, &mut output).unwrap();
        let mut orders: Vec<u64> = state.type_states[&orders_type_id]
            .nodes
            .iter()
            .map(|n| n.global_id)
            .collect();
        orders.sort_unstable();
        assert_eq!(orders, vec![0, 2], "hop 1 orders fused={fused}");
        let hop2_dsts: Vec<u64> = output
            .edges
            .iter()
            .filter(|&&(_, e_rel_id, _, _)| e_rel_id as usize == rel_fwd_id)
            .map(|&(_, _, _, dst_local_id)| {
                state.type_states[&users_type_id].nodes[dst_local_id as usize].global_id
            })
            .collect();
        assert_eq!(hop2_dsts, vec![1, 1], "hop 2 forward dsts fused={fused}");
    }
}

#[test]
fn pseudo_time_cutoff_filters_sidecar_edges() {
    let fx = EdgeVersionsFixture::new();

    // Reverse sidecar: user 0 at tau=150 has live orders [0, 1].
    // Pseudo-time on orders: order 0 has time=1 (visible), order 1 has time=3 (hidden at seed_time=1).
    let order_times = [1u8, 3, 1];
    let rev_plan = SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([(
                "users_to_orders".to_string(),
                EdgeVersionsFixture::tmr_spec(4),
            )]),
            default_fanout: None,
        }],
    };
    for fused in [true, false] {
        let batch = fx
            .engine
            .sample_runtime_batch(
                &fx.reader,
                "",
                &[0],
                DatasetId::nil(),
                &rev_plan,
                &flags(fused),
                None,
                None,
                None,
                true,
                Some(NodeRangeSeed {
                    rhs_node_type: "users",
                    seed_time: 150,
                }),
                Some(PseudoTimeFilter {
                    node_type: "orders",
                    times: &order_times,
                    seed_time: 1,
                }),
                None,
            )
            .unwrap();
        assert_eq!(
            batch.graphs["main"]
                .node_ids
                .get("orders")
                .cloned()
                .unwrap_or_default(),
            vec![0],
            "reverse sidecar cutoff fused={fused}"
        );
    }

    // Forward sidecar: order 0 at tau=150 -> user 0. Hide user 0 with time=3 > seed_time=1.
    let user_times = [3u8, 1, 1];
    let fwd_plan = SamplingPlan {
        layers: vec![LayerSpec {
            fanouts: HashMap::from([(
                "orders_to_users".to_string(),
                EdgeVersionsFixture::tmr_spec(4),
            )]),
            default_fanout: None,
        }],
    };
    for fused in [true, false] {
        let batch = fx
            .engine
            .sample_runtime_batch(
                &fx.reader,
                "",
                &[0],
                DatasetId::nil(),
                &fwd_plan,
                &flags(fused),
                None,
                None,
                None,
                true,
                Some(NodeRangeSeed {
                    rhs_node_type: "orders",
                    seed_time: 150,
                }),
                Some(PseudoTimeFilter {
                    node_type: "users",
                    times: &user_times,
                    seed_time: 1,
                }),
                None,
            )
            .unwrap();
        assert!(
            batch.graphs["main"]
                .node_ids
                .get("users")
                .is_none_or(|ids| ids.is_empty()),
            "forward sidecar cutoff fused={fused}"
        );
    }
}

#[test]
fn uniform_mode_and_missing_anchor_refused_in_fused_and_non_fused() {
    let fx = EdgeVersionsFixture::new();

    for mode in [SamplingMode::Uniform, SamplingMode::DeterministicUniform] {
        for (seed_type, rel_name) in [
            ("orders", "orders_to_users"),
            ("users", "users_to_orders"),
        ] {
            let plan = SamplingPlan {
                layers: vec![LayerSpec {
                    fanouts: HashMap::from([(
                        rel_name.to_string(),
                        FanoutSpec {
                            fanout: 4,
                            mode: mode.clone(),
                            absent_key_policy: AbsentKeyPolicy::UniformFallback,
                        },
                    )]),
                    default_fanout: None,
                }],
            };
            for fused in [true, false] {
                let req = BatchSamplingRequest {
                    dataset_id: DatasetId::nil(),
                    seed_nodes: HashMap::from([(seed_type.to_string(), vec![0])]),
                    seed_timestamps: Some(HashMap::from([(seed_type.to_string(), vec![150])])),
                    seed_timestamp_unit: TimeUnit::Seconds,
                    plan: plan.clone(),
                    flags: flags(fused),
                };
                let mut state = SamplingState::default();
                let mut output = InMemoryOutput::default();
                let err = fx.engine.sample(&req, &mut state, &mut output).unwrap_err();
                assert!(
                    matches!(err, EngineError::InvalidRequest(_)),
                    "expected InvalidRequest for mode={mode:?} rel={rel_name} fused={fused}, got {err:?}"
                );
            }
        }
    }

    // Missing anchor tau MUST be refused in BOTH fused AND non-fused modes!
    for fused in [true, false] {
        for (seed_type, seed_id, rel_name) in [
            ("orders", 0, "orders_to_users"),
            ("orders", 2, "orders_to_users"),
            ("users", 0, "users_to_orders"),
        ] {
            let err = fx
                .sample_neighbors(seed_type, seed_id, None, rel_name, 4, fused)
                .unwrap_err();
            assert!(
                matches!(err, EngineError::InvalidRequest(_)),
                "expected InvalidRequest for missing anchor on {rel_name} node={seed_id} fused={fused}, got {err:?}"
            );
        }
    }
}

#[test]
fn engine_load_refuses_edge_versioned_index() {
    let fx = EdgeVersionsFixture::new();
    let err = DiskGraphEngine::load(&fx.root, Some(7), Some(1))
        .err()
        .expect("load must refuse edge-versioned index");
    assert!(
        matches!(err, EngineError::InvalidRequest(_))
            && err.to_string().contains("versions sidecar"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn engine_from_reader_supports_open_subset_with_edge_versions() {
    let fx = EdgeVersionsFixture::new();
    let meta_path = fx.root.join("index_metadata.json");

    for (keep_table, expected_rel, skipped_rel) in [
        ("orders", "orders_to_users", "users_to_orders"),
        ("users", "users_to_orders", "orders_to_users"),
    ] {
        let only = std::collections::HashSet::from([keep_table.to_string()]);
        let subset_reader =
            Arc::new(GraphIndexReader::open_subset(&meta_path, &fx.root, &only).unwrap());
        assert!(subset_reader.edge_versions(expected_rel).is_some());
        assert!(subset_reader.edge_versions(skipped_rel).is_none());

        let engine = DiskGraphEngine::from_reader(Arc::clone(&subset_reader), Some(7), Some(1))
            .expect("from_reader must succeed on open_subset with _edges sidecar");
        assert!(engine.node_type_to_id.contains_key(keep_table));
        assert_eq!(engine.node_type_to_id.len(), 1);
    }
}
