// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap, HashSet};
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
    ReverseEdgeInterval, ReverseShardWriter, ShardEdgeVersionsMeta, EDGE_VERSIONS_DIR,
    EDGE_VERSIONS_FORMAT_VERSION, NULL_DST,
};
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_index::layout::{OffsetFileHeader, RelationLayout, EDGES_FILENAME, OFFSETS_FILENAME};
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
    let mut builder = RowPackContextBuilder::new(cols, RowPackConfig::default());
    for &id in ids {
        builder.observe_row(&[ValueRef::Int64(id)]).unwrap();
    }
    let ctx = builder.finish().unwrap();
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
            encoder.encode_row_into(&[ValueRef::Int64(id)], &mut row, &mut scratch).unwrap();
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
        let mut rec = Vec::new();
        for edges in node_rels {
            assert!(edges.len() < 128);
            rec.push(edges.len() as u8);
        }
        rec.extend_from_slice(&(row.len() as u16).to_le_bytes());
        for (layout, edges) in layouts.iter().zip(node_rels) {
            for &(dst, sk) in edges {
                let packed = (dst as u128) | ((sk as u128) << layout.dst_bits);
                rec.extend_from_slice(&packed.to_le_bytes()[..layout.entry_bytes]);
            }
        }
        rec.extend_from_slice(row);
        edges_file.write_all(&rec).unwrap();
        lens.push(rec.len() as u64);
    }
    edges_file.flush().unwrap();

    let n = node_rows.len() as u64;
    let mut offsets = bincode::serialize(&OffsetFileHeader::new(n, n + 1)).unwrap();
    if n > 0 {
        offsets.extend_from_slice(&((n + 1) as u16).to_le_bytes());
        offsets.extend_from_slice(&0u64.to_le_bytes());
        for &len in &lens {
            offsets.extend_from_slice(&(len as u16).to_le_bytes());
        }
    }
    fs::write(dir.join(OFFSETS_FILENAME), offsets).unwrap();
}

fn node_type_meta(name: &str, max_id: u64, ranges: &[(u64, u64)], ctx: String) -> NodeTypeMetadata {
    NodeTypeMetadata {
        name: name.into(),
        max_id,
        shards: ranges
            .iter()
            .map(|&(min_id, max_id)| NodeShardMetadata { min_id, max_id, node_data_paths: None })
            .collect(),
        has_node_data: true,
        node_data_compression: Some(NodeDataCompression { codec: "rowpack".into(), context_path: ctx }),
        primary_key_map: None,
        create_time_col: None,
        end_time_col: None,
    }
}

fn edge_rel_meta(
    name: &str,
    src: &str,
    dst: &str,
    ranges: &[(u64, u64)],
    reverse_of: Option<&str>,
) -> EdgeRelationMetadata {
    EdgeRelationMetadata {
        name: name.into(),
        src_type: src.into(),
        dst_type: dst.into(),
        dest_sort_key_bits: None,
        dest_sort_key: None,
        format: EdgeStorageFormat::Binary,
        shards: ranges
            .iter()
            .map(|&(src_min_id, src_max_id)| EdgeShardMetadata {
                path: String::new(),
                src_min_id,
                src_max_id,
            })
            .collect(),
        reverse_of: reverse_of.map(str::to_string),
    }
}

fn rev_iv(src_id: u64, t_start: i64, t_end: i64) -> ReverseEdgeInterval {
    ReverseEdgeInterval { src_id, t_start, t_end, sort_key: 0 }
}

fn rel_ev_meta(
    direction: EdgeVersionDirection,
    src: &str,
    dst: &str,
    shard: ShardEdgeVersionsMeta,
) -> RelationEdgeVersionsMeta {
    RelationEdgeVersionsMeta {
        direction,
        src_type: src.into(),
        dst_type: dst.into(),
        has_sort_key: false,
        shards: vec![shard],
    }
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

fn plan_layers(layers: &[(&str, u32, SamplingMode)]) -> SamplingPlan {
    SamplingPlan {
        layers: layers
            .iter()
            .map(|&(rel, fanout, ref mode)| LayerSpec {
                fanouts: HashMap::from([(
                    rel.to_string(),
                    FanoutSpec {
                        fanout,
                        mode: mode.clone(),
                        absent_key_policy: AbsentKeyPolicy::UniformFallback,
                    },
                )]),
                default_fanout: None,
            })
            .collect(),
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

        // Empty orders shard 0 exercises engine shard compaction
        let node_types = vec![
            node_type_meta("orders", 2, &[(1, 0), (0, 2)], orders_ctx),
            node_type_meta("users", 2, &[(0, 2)], users_ctx),
            node_type_meta("regions", 1, &[(0, 1)], regions_ctx),
        ];
        let edge_relations = vec![
            edge_rel_meta("orders_to_users", "orders", "users", &[(1, 0), (0, 2)], Some("users_to_orders")),
            edge_rel_meta("users_to_orders", "users", "orders", &[(0, 2)], Some("orders_to_users")),
            edge_rel_meta("users_to_regions", "users", "regions", &[(0, 2)], None),
        ];
        let metadata = DatasetMetadata {
            dataset_name: "edge_versions_sampler".into(),
            index_build_id: Some(BUILD_ID.into()),
            parent_index_build_id: None,
            required_features: Vec::new(),
            node_types: node_types.clone(),
            edge_relations: edge_relations.clone(),
            timestamp_unit: TimeUnit::Seconds,
        };
        fs::write(root.join("index_metadata.json"), serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();

        let layouts_for = |src: &str| {
            let rels: Vec<_> = edge_relations.iter().filter(|r| r.src_type == src).cloned().collect();
            compute_relation_layouts(&rels, &node_types).unwrap()
        };
        let orders_layouts = layouts_for("orders");
        write_shard(&root.join("nodes/orders/shard-00000"), &orders_layouts, &[], &[]);
        write_shard(
            &root.join("nodes/orders/shard-00001"),
            &orders_layouts,
            &[vec![vec![]], vec![vec![(2, 0)]], vec![vec![(1, 0)]]],
            &order_rows,
        );
        write_shard(
            &root.join("nodes/users/shard-00000"),
            &layouts_for("users"),
            &[
                vec![vec![], vec![(0, 0)]],
                vec![vec![(2, 0)], vec![(1, 0)]],
                vec![vec![(1, 0)], vec![(1, 0)]],
            ],
            &user_rows,
        );
        write_shard(
            &root.join("nodes/regions/shard-00000"),
            &layouts_for("regions"),
            &[vec![], vec![]],
            &region_rows,
        );

        let edges_root = root.join(VERSIONS_DIR).join(EDGE_VERSIONS_DIR);
        let mut fwd = ForwardShardWriter::create(
            &relation_shard_dir(&edges_root, "orders_to_users", 1),
            1,
            3,
            false,
        )
        .unwrap();
        // local 2 omitted -> falls through to base CSR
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
        let fwd_meta = fwd.finish().unwrap();

        let mut rev = ReverseShardWriter::create(
            &relation_shard_dir(&edges_root, "users_to_orders", 0),
            0,
            3,
            false,
        )
        .unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 0,
            open: vec![],
            closed: vec![rev_iv(0, 100, 200), rev_iv(1, 100, 250)],
        })
        .unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 1,
            open: vec![rev_iv(2, 0, i64::MAX)],
            closed: vec![rev_iv(0, 200, 300)],
        })
        .unwrap();
        rev.push(&ReverseEdgeEntry {
            local: 2,
            open: vec![rev_iv(1, 250, i64::MAX)],
            closed: vec![],
        })
        .unwrap();
        let rev_meta = rev.finish().unwrap();

        write_edge_manifest(
            &edges_root,
            &EdgeVersionsManifest {
                format_version: EDGE_VERSIONS_FORMAT_VERSION,
                base_index_build_id: BUILD_ID.into(),
                timestamp_unit: TimeUnit::Seconds,
                relations: BTreeMap::from([
                    ("orders_to_users".into(), rel_ev_meta(EdgeVersionDirection::Forward, "orders", "users", fwd_meta)),
                    ("users_to_orders".into(), rel_ev_meta(EdgeVersionDirection::Reverse, "users", "orders", rev_meta)),
                ]),
            },
        )
        .unwrap();

        let reader = Arc::new(GraphIndexReader::open(&root.join("index_metadata.json"), &root).unwrap());
        let engine = DiskGraphEngine::from_reader(Arc::clone(&reader), Some(7), Some(2)).unwrap();
        Self { _dir: dir, root, reader, engine }
    }

    fn sample_plan(
        &self,
        seed_type: &str,
        seed_id: u64,
        tau: Option<i64>,
        plan: &SamplingPlan,
        fused: bool,
    ) -> Result<(SamplingState, InMemoryOutput), EngineError> {
        let req = BatchSamplingRequest {
            dataset_id: DatasetId::nil(),
            seed_nodes: HashMap::from([(seed_type.to_string(), vec![seed_id])]),
            seed_timestamps: tau.map(|t| HashMap::from([(seed_type.to_string(), vec![t])])),
            seed_timestamp_unit: TimeUnit::Seconds,
            plan: plan.clone(),
            flags: flags(fused),
        };
        let mut state = SamplingState::default();
        let mut output = InMemoryOutput::default();
        self.engine.sample(&req, &mut state, &mut output)?;
        Ok((state, output))
    }

    fn edge_dsts(&self, state: &SamplingState, output: &InMemoryOutput, rel_name: &str) -> Vec<u64> {
        let rel_id = self.engine.rel_name_to_id[rel_name];
        let dst_tid = self.engine.relation_info[rel_id];
        let mut dsts: Vec<u64> = output
            .edges
            .iter()
            .filter(|&&(_, e_rel, _, _)| e_rel as usize == rel_id)
            .map(|&(_, _, _, dst_lid)| state.type_states[&dst_tid].nodes[dst_lid as usize].global_id)
            .collect();
        dsts.sort_unstable();
        dsts
    }

    fn sample_neighbors(
        &self,
        seed_type: &str,
        seed_id: u64,
        tau: Option<i64>,
        rel_name: &str,
        fused: bool,
    ) -> Result<Vec<u64>, EngineError> {
        let plan = plan_layers(&[(rel_name, 4, SamplingMode::TemporalMostRecent)]);
        let (state, output) = self.sample_plan(seed_type, seed_id, tau, &plan, fused)?;
        Ok(self.edge_dsts(&state, &output, rel_name))
    }
}

#[test]
fn forward_and_reverse_mutable_fk_fused_and_non_fused() {
    let fx = EdgeVersionsFixture::new();
    type TimelineCase<'a> = (&'a str, u64, &'a str, &'a [(i64, &'a [u64])]);
    let cases: &[TimelineCase<'_>] = &[
        ("orders", 0, "orders_to_users", &[(50, &[]), (100, &[0]), (150, &[0]), (200, &[1]), (250, &[1]), (300, &[]), (500, &[])]),
        ("orders", 1, "orders_to_users", &[(50, &[]), (100, &[0]), (200, &[0]), (250, &[2]), (500, &[2])]),
        ("orders", 2, "orders_to_users", &[(50, &[1]), (200, &[1]), (500, &[1])]),
        ("users", 0, "users_to_orders", &[(50, &[]), (100, &[0, 1]), (150, &[0, 1]), (200, &[1]), (250, &[]), (300, &[])]),
        ("users", 1, "users_to_orders", &[(100, &[2]), (200, &[0, 2]), (250, &[0, 2]), (300, &[2])]),
        ("users", 2, "users_to_orders", &[(200, &[]), (250, &[1]), (400, &[1])]),
    ];
    for fused in [true, false] {
        for &(seed_type, seed_id, rel, timeline) in cases {
            for &(tau, expected) in timeline {
                let got = fx.sample_neighbors(seed_type, seed_id, Some(tau), rel, fused).unwrap();
                assert_eq!(got, expected, "{seed_type}:{seed_id} {rel} tau={tau} fused={fused}");
            }
        }
    }
}

#[test]
fn multi_hop_carries_root_anchor_tau_across_hops() {
    let fx = EdgeVersionsFixture::new();
    let static_hop = plan_layers(&[
        ("orders_to_users", 4, SamplingMode::TemporalMostRecent),
        ("users_to_regions", 4, SamplingMode::TemporalMostRecent),
    ]);
    let mutable_hop = plan_layers(&[
        ("users_to_orders", 4, SamplingMode::TemporalMostRecent),
        ("orders_to_users", 4, SamplingMode::TemporalMostRecent),
    ]);
    let region_tid = fx.engine.node_type_to_id["regions"];
    let orders_tid = fx.engine.node_type_to_id["orders"];

    for fused in [true, false] {
        for &(tau, expected) in &[(150, &[0u64][..]), (220, &[1][..]), (350, &[][..])] {
            let (state, _) = fx.sample_plan("orders", 0, Some(tau), &static_hop, fused).unwrap();
            let mut got: Vec<u64> = state
                .type_states
                .get(&region_tid)
                .map(|ts| ts.nodes.iter().map(|n| n.global_id).collect())
                .unwrap_or_default();
            got.sort_unstable();
            assert_eq!(got, expected, "tau={tau} fused={fused}");
        }

        let (state, output) = fx.sample_plan("users", 1, Some(220), &mutable_hop, fused).unwrap();
        let mut orders: Vec<u64> = state.type_states[&orders_tid].nodes.iter().map(|n| n.global_id).collect();
        orders.sort_unstable();
        assert_eq!(orders, vec![0, 2], "hop 1 fused={fused}");
        assert_eq!(fx.edge_dsts(&state, &output, "orders_to_users"), vec![1, 1], "hop 2 fused={fused}");
    }
}

#[test]
fn pseudo_time_cutoff_filters_sidecar_edges() {
    let fx = EdgeVersionsFixture::new();
    let cases = [
        ("users", "users_to_orders", "orders", &[1u8, 3, 1][..], &[0u64][..]),
        ("orders", "orders_to_users", "users", &[3, 1, 1][..], &[][..]),
    ];
    for (seed_type, rel, dst_type, times, expected) in cases {
        let plan = plan_layers(&[(rel, 4, SamplingMode::TemporalMostRecent)]);
        for fused in [true, false] {
            let batch = fx
                .engine
                .sample_runtime_batch(
                    &fx.reader,
                    "",
                    &[0],
                    DatasetId::nil(),
                    &plan,
                    &flags(fused),
                    None,
                    None,
                    None,
                    true,
                    Some(NodeRangeSeed { rhs_node_type: seed_type, seed_time: 150 }),
                    Some(PseudoTimeFilter { node_type: dst_type, times, seed_time: 1 }),
                    None,
                )
                .unwrap();
            assert_eq!(
                batch.graphs["main"].node_ids.get(dst_type).cloned().unwrap_or_default(),
                expected,
                "{rel} fused={fused}"
            );
        }
    }
}

#[test]
fn uniform_mode_and_missing_anchor_refused_in_fused_and_non_fused() {
    let fx = EdgeVersionsFixture::new();
    for fused in [true, false] {
        for mode in [SamplingMode::Uniform, SamplingMode::DeterministicUniform] {
            for (seed_type, rel) in [("orders", "orders_to_users"), ("users", "users_to_orders")] {
                let plan = plan_layers(&[(rel, 4, mode.clone())]);
                let err = fx.sample_plan(seed_type, 0, Some(150), &plan, fused).err().unwrap();
                assert!(matches!(err, EngineError::InvalidRequest(_)), "mode={mode:?} {rel} fused={fused}");
            }
        }
        for (seed_type, seed_id, rel) in [
            ("orders", 0, "orders_to_users"),
            ("orders", 2, "orders_to_users"),
            ("users", 0, "users_to_orders"),
        ] {
            let err = fx.sample_neighbors(seed_type, seed_id, None, rel, fused).unwrap_err();
            assert!(matches!(err, EngineError::InvalidRequest(_)), "missing anchor {rel}:{seed_id} fused={fused}");
        }
    }
}

#[test]
fn engine_load_refuses_edge_versioned_index() {
    let fx = EdgeVersionsFixture::new();
    let err = DiskGraphEngine::load(&fx.root, Some(7), Some(1)).err().expect("expected error");
    assert!(matches!(err, EngineError::InvalidRequest(_)) && err.to_string().contains("versions sidecar"));
}

#[test]
fn engine_load_refuses_v2_required_features_without_manifests() {
    let dir = tempfile::tempdir().unwrap();
    let meta = diskgraph_core::metadata::DatasetMetadata {
        dataset_name: "test".into(),
        index_build_id: Some("b1".into()),
        parent_index_build_id: None,
        timestamp_unit: diskgraph_core::time::TimeUnit::Seconds,
        required_features: vec![diskgraph_core::metadata::FEATURE_VERSIONS_V2.into()],
        node_types: vec![],
        edge_relations: vec![],
    };
    std::fs::write(
        dir.path().join(diskgraph_core::metadata::INDEX_METADATA_V2_FILENAME),
        serde_json::to_vec(&meta).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join(diskgraph_core::metadata::INDEX_METADATA_FILENAME),
        serde_json::to_vec(&diskgraph_core::metadata::v2_metadata_stub_json(&meta)).unwrap(),
    )
    .unwrap();
    let err = DiskGraphEngine::load(dir.path(), Some(7), Some(1))
        .err()
        .expect("expected required_features refusal");
    assert!(
        matches!(err, EngineError::InvalidRequest(_)) && err.to_string().contains("requires features"),
        "unexpected error: {err}"
    );
}

#[test]
fn zero_fanout_does_not_require_anchor_on_versioned_edges() {
    let fx = EdgeVersionsFixture::new();
    for fused in [true, false] {
        for (seed_type, rel) in [("orders", "orders_to_users"), ("users", "users_to_orders")] {
            let plan = plan_layers(&[(rel, 0, SamplingMode::TemporalMostRecent)]);
            fx.sample_plan(seed_type, 0, None, &plan, fused)
                .unwrap_or_else(|e| panic!("fanout=0 on {rel} fused={fused} should succeed without anchor: {e}"));
        }
    }
}

#[test]
fn engine_from_reader_supports_open_subset_with_edge_versions() {
    let fx = EdgeVersionsFixture::new();
    let meta_path = fx.root.join("index_metadata.json");
    for (keep, expected_rel, skipped_rel) in [
        ("orders", "orders_to_users", "users_to_orders"),
        ("users", "users_to_orders", "orders_to_users"),
    ] {
        let subset = Arc::new(
            GraphIndexReader::open_subset(&meta_path, &fx.root, &HashSet::from([keep.into()])).unwrap(),
        );
        assert!(subset.edge_versions(expected_rel).is_some());
        assert!(subset.edge_versions(skipped_rel).is_none());
        let engine = DiskGraphEngine::from_reader(subset, Some(7), Some(1)).unwrap();
        assert_eq!(engine.node_type_to_id.len(), 1);
        assert!(engine.node_type_to_id.contains_key(keep));
    }
}
