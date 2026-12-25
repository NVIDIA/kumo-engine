// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DISKGRAPH_VERIFY_INDEX=<index dir> [DISKGRAPH_VERIFY_SEED_TYPE=customers]
//! [DISKGRAPH_VERIFY_ANCHOR=<unix s>] cargo test --release -p diskgraph-engine
//! --test per_seed_recording_real_graph -- --ignored

use diskgraph_core::sampling::*;
use diskgraph_engine::engine::DiskGraphEngine;
use diskgraph_engine::output::InMemoryOutput;
use diskgraph_engine::state::StatePool;
use std::collections::HashMap;

const PLAN6: [u32; 6] = [24, 8, 6, 8, 6, 8];

fn request(seed_type: &str, seeds: &[u64], anchors: &[i64], hops: usize) -> BatchSamplingRequest {
    let layers = PLAN6[..hops]
        .iter()
        .map(|&fanout| LayerSpec {
            walks: Vec::new(),
            fanouts: HashMap::new(),
            default_fanout: Some(FanoutSpec {
                fanout,
                mode: SamplingMode::TemporalMostRecent,
                absent_key_policy: AbsentKeyPolicy::UniformFallback,
            }),
        })
        .collect();
    BatchSamplingRequest {
        dataset_id: diskgraph_core::dataset::DatasetId::nil(),
        seed_nodes: [(seed_type.to_string(), seeds.to_vec())].into(),
        seed_timestamps: Some([(seed_type.to_string(), anchors.to_vec())].into()),
        seed_timestamp_unit: diskgraph_core::time::TimeUnit::Seconds,
        plan: SamplingPlan { layers },
        flags: SamplingFlags {
            replace: false,
            directed: true,
            disjoint: true,
            return_edge_id: false,
            adaptive: false,
            fused_feature_fetching: false,
            swap_edge_direction: true,
        },
    }
}

#[test]
#[ignore = "needs DISKGRAPH_VERIFY_INDEX"]
fn per_seed_recording_matches_legacy_on_real_graph() {
    let index = std::env::var("DISKGRAPH_VERIFY_INDEX").expect("DISKGRAPH_VERIFY_INDEX");
    let seed_type =
        std::env::var("DISKGRAPH_VERIFY_SEED_TYPE").unwrap_or_else(|_| "customers".into());
    let anchor: i64 =
        std::env::var("DISKGRAPH_VERIFY_ANCHOR").map_or(1_734_566_399, |s| s.parse().unwrap());
    let mut engine = DiskGraphEngine::load(std::path::Path::new(&index), Some(0), Some(4)).unwrap();
    let (lo, hi) = engine.node_type_id_range(&seed_type).unwrap();
    let (batch, batches) = (512usize, 6usize);
    let n = batch * batches;
    let seeds: Vec<u64> = (0..n as u64)
        .map(|i| lo + i * (hi - lo) / n as u64)
        .collect();
    let anchors: Vec<i64> = (0..n)
        .map(|i| {
            if (i / batch) % 2 == 0 {
                anchor
            } else {
                anchor - (i as i64 * 7_919) % 31_536_000
            }
        })
        .collect();

    for hops in 2..=6 {
        let mut runs = Vec::new();
        for legacy in [false, true, true] {
            engine.legacy_recording = legacy;
            let pool = StatePool::new();
            let mut out = Vec::new();
            for (s, a) in seeds.chunks(batch).zip(anchors.chunks(batch)) {
                let mut state = pool.acquire();
                let mut output = InMemoryOutput::new();
                engine
                    .sample(&request(&seed_type, s, a, hops), &mut state, &mut output)
                    .unwrap();
                let mut types: Vec<_> = state.type_states.iter().collect();
                types.sort_by_key(|(t, _)| **t);
                let nodes: Vec<Vec<(u64, u32, u32, u32)>> = types
                    .iter()
                    .map(|(_, ts)| {
                        ts.nodes
                            .iter()
                            .map(|r| (r.global_id, r.seed_index, r.local_id, r.seed_type_id))
                            .collect()
                    })
                    .collect();
                let frontier: Vec<Vec<u64>> = types
                    .iter()
                    .map(|(_, ts)| ts.next_frontier.iter().map(|r| r.global_id).collect())
                    .collect();
                out.push((
                    output.edges,
                    nodes,
                    frontier,
                    state.stats.nodes_per_type.clone(),
                    state.stats.edges_per_type.clone(),
                ));
            }
            runs.push(out);
        }
        let edges: usize = runs[0].iter().map(|r| r.0.len()).sum();
        assert!(edges > 0);
        assert!(
            runs[1] == runs[2],
            "hops {hops}: legacy recording is not deterministic across states"
        );
        assert!(
            runs[0] == runs[1],
            "hops {hops}: per-seed recording differs from legacy"
        );
        println!("hops {hops}: {n} seeds, {edges} edges identical");
    }
}

#[cfg(target_os = "linux")]
fn read_nvme_reads_completed(dev_name: &str) -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/diskstats") else {
        return 0;
    };
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 6 && parts[2] == dev_name {
            return parts[3].parse::<u64>().unwrap_or(0);
        }
    }
    0
}

#[cfg(target_os = "linux")]
fn evict_and_check_table_file(
    engine: &DiskGraphEngine,
    index_dir: &std::path::Path,
    table_name: &str,
    filename: &str,
) -> (usize, usize) {
    use diskgraph_index::io_uring_io::{evict_file_cache, file_resident_pages};
    if let Some(&tid) = engine.node_type_to_id.get(table_name) {
        for shard in &engine.readers[tid] {
            shard.reader.evict_payload_mmaps();
            std::hint::black_box(shard.reader.warm_offsets_in_ram());
        }
    }
    let table_dir = index_dir.join("nodes").join(table_name.to_lowercase());
    let mut entries: Vec<_> = std::fs::read_dir(&table_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    let mut res_sum = 0usize;
    let mut tot_sum = 0usize;
    for entry in entries {
        let fpath = entry.path().join(filename);
        if fpath.is_file() {
            evict_file_cache(&fpath).unwrap();
            let (r, t) = file_resident_pages(&fpath).unwrap();
            res_sum += r;
            tot_sum += t;
        }
    }
    (res_sum, tot_sum)
}

#[cfg(target_os = "linux")]
fn check_table_file_residency(
    index_dir: &std::path::Path,
    table_name: &str,
    filename: &str,
) -> (usize, usize) {
    use diskgraph_index::io_uring_io::file_resident_pages;
    let table_dir = index_dir.join("nodes").join(table_name.to_lowercase());
    let mut entries: Vec<_> = std::fs::read_dir(&table_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    let mut res_sum = 0usize;
    let mut tot_sum = 0usize;
    for entry in entries {
        let fpath = entry.path().join(filename);
        if fpath.is_file() {
            let (r, t) = file_resident_pages(&fpath).unwrap();
            res_sum += r;
            tot_sum += t;
        }
    }
    (res_sum, tot_sum)
}

struct FeatureCollector {
    batches: Vec<arrow_array::RecordBatch>,
}

impl diskgraph_engine::output::OutputHandler for FeatureCollector {
    fn handle_schema(&mut self, _schema: arrow_schema::SchemaRef) -> diskgraph_engine::errors::Result<()> {
        Ok(())
    }
    fn handle_edge(&mut self, _hop: usize, _rel_id: u16, _src: u32, _dst: u32) -> diskgraph_engine::errors::Result<()> {
        Ok(())
    }
    fn handle_feature_batch(&mut self, batch: arrow_array::RecordBatch) -> diskgraph_engine::errors::Result<()> {
        self.batches.push(batch);
        Ok(())
    }
    fn handle_fused_features(&mut self, _tid: usize, _batch: arrow_array::RecordBatch) -> diskgraph_engine::errors::Result<()> {
        Ok(())
    }
    fn finalize(&mut self, _state: &diskgraph_engine::state::SamplingState) -> diskgraph_engine::errors::Result<()> {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs DISKGRAPH_BENCH_V5_INDEX"]
fn cold_nvme_io_uring_benchmark_and_parity() {
    use diskgraph_index::io_uring_io::{IoConfig, IoMode};
    use diskgraph_index::layout::{EDGES_FILENAME, FEATURES_FILENAME};
    use std::path::Path;
    use std::time::Instant;

    let v5_dir = std::env::var("DISKGRAPH_BENCH_V5_INDEX").expect("DISKGRAPH_BENCH_V5_INDEX");
    let v5_combined_dir = std::env::var("DISKGRAPH_BENCH_V5_COMBINED_INDEX").ok();
    let nvme_dev = std::env::var("DISKGRAPH_BENCH_NVME_DEV").unwrap_or_else(|_| "nvme1n1".into());
    let threads: usize = std::env::var("DISKGRAPH_BENCH_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let qd: usize = std::env::var("DISKGRAPH_BENCH_QD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let feat_batch_size: usize = std::env::var("DISKGRAPH_BENCH_FEAT_BATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8_192);
    let feat_batches: usize = std::env::var("DISKGRAPH_BENCH_FEAT_BATCHES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let v5_path = Path::new(&v5_dir);

    // Deterministic PRNG for cold random feature gathers across 24.5M events (7.24 GB features.bin).
    let (ev_lo, ev_hi) = {
        let probe = DiskGraphEngine::load_with_io_config(
            v5_path,
            Some(7),
            Some(threads),
            IoConfig::mmap_default(),
        )
        .unwrap();
        probe.node_type_id_range("events").unwrap()
    };
    let span = ev_hi - ev_lo + 1;
    let mut rng_state = 0xD15C_60A9_9E37_79B9u64;
    let mut feat_id_batches: Vec<Vec<u64>> = Vec::with_capacity(feat_batches);
    for _ in 0..feat_batches {
        let mut ids = Vec::with_capacity(feat_batch_size);
        for _ in 0..feat_batch_size {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ids.push(ev_lo + (rng_state % span));
        }
        feat_id_batches.push(ids);
    }

    println!(
        "\n=== COLD-NVMe FEATURE GATHER BENCHMARK (table=events, range=[{ev_lo}..={ev_hi}], batch_size={feat_batch_size}, batches={feat_batches}, threads={threads}, qd={qd}) ==="
    );
    let mut ref_batches: Option<Vec<Vec<arrow_array::RecordBatch>>> = None;
    for mode in [IoMode::Mmap, IoMode::IoUring, IoMode::DirectIoUring] {
        let engine = DiskGraphEngine::load_with_io_config(
            v5_path,
            Some(7),
            Some(threads),
            IoConfig {
                feature_io: mode,
                walk_io: IoMode::Mmap,
                qd,
            },
        )
        .unwrap();
        let events_tid = engine.node_type_to_id["events"];

        // Warm worker threads + ring initialization on 1 tiny batch, then evict everything cold.
        {
            let mut warm_out = FeatureCollector { batches: Vec::new() };
            engine
                .fetch_features_for_type(events_tid, &feat_id_batches[0][..64], &[], &mut warm_out)
                .unwrap();
        }

        let mut total_elapsed = 0.0f64;
        let mut total_nvme_ios = 0u64;
        let mut batch_ms = Vec::with_capacity(feat_batches);
        let mut total_pages = 0usize;
        let mut all_outputs = Vec::with_capacity(feat_batches);

        for ids in &feat_id_batches {
            let (pre_res, tot_p) =
                evict_and_check_table_file(&engine, v5_path, "events", FEATURES_FILENAME);
            assert_eq!(pre_res, 0, "events/features.bin not cold before batch: {pre_res}/{tot_p}");
            total_pages = tot_p;

            let io_before = read_nvme_reads_completed(&nvme_dev);
            let mut out = FeatureCollector { batches: Vec::new() };
            let t0 = Instant::now();
            engine
                .fetch_features_for_type(events_tid, ids, &[], &mut out)
                .unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let io_after = read_nvme_reads_completed(&nvme_dev);

            total_elapsed += dt;
            total_nvme_ios += io_after.saturating_sub(io_before);
            batch_ms.push(dt * 1000.0);
            all_outputs.push(out.batches);
        }
        let (post_res_pages, _) = check_table_file_residency(v5_path, "events", FEATURES_FILENAME);

        if let Some(expected) = &ref_batches {
            assert_eq!(expected.len(), all_outputs.len());
            for (b_exp, b_got) in expected.iter().zip(&all_outputs) {
                assert_eq!(b_exp.len(), b_got.len());
                for (rb_a, rb_b) in b_exp.iter().zip(b_got) {
                    assert_eq!(rb_a, rb_b, "feature batch mismatch for {mode:?}");
                }
            }
        } else {
            ref_batches = Some(all_outputs);
        }

        batch_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean_ms = (total_elapsed * 1000.0) / feat_batches as f64;
        let p50_ms = batch_ms[feat_batches / 2];
        let logical_iops = (feat_batch_size * feat_batches) as f64 / total_elapsed;
        let nvme_iops = total_nvme_ios as f64 / total_elapsed;
        let cache_pct = if total_pages > 0 {
            100.0 * post_res_pages as f64 / total_pages as f64
        } else {
            0.0
        };
        println!(
            "  mode={mode:?}: mean={mean_ms:.2} ms/batch | p50={p50_ms:.2} ms/batch | logical_gathers={logical_iops:.0}/s | nvme_iops={nvme_iops:.0} IOPS (total_nvme_reads={total_nvme_ios}) | post_batch_page_cache={post_res_pages}/{total_pages} ({cache_pct:.2}%)"
        );
        if mode == IoMode::DirectIoUring {
            assert_eq!(
                post_res_pages, 0,
                "DirectIoUring polluted page cache with {post_res_pages} pages"
            );
        }
    }

    // --- Arm B: Cold-NVMe Multi-Root Walk Benchmark (1-step lowered EdgeTableSpec on dev_v5_combined) ---
    if let Some(comb_dir) = v5_combined_dir {
        let comb_path = Path::new(&comb_dir);
        let walk_batch_size: usize = std::env::var("DISKGRAPH_BENCH_WALK_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let walk_batches: usize = std::env::var("DISKGRAPH_BENCH_WALK_BATCHES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let budget: u32 = std::env::var("DISKGRAPH_BENCH_WALK_BUDGET")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1_000);

        let (p_lo, p_hi) = {
            let probe = DiskGraphEngine::load_with_io_config(
                comb_path,
                Some(11),
                Some(threads),
                IoConfig::mmap_default(),
            )
            .unwrap();
            probe.node_type_id_range("products").unwrap()
        };
        let p_span = p_hi - p_lo + 1;
        let mut seed_batches = Vec::with_capacity(walk_batches);
        for _ in 0..walk_batches {
            let mut seeds = Vec::with_capacity(walk_batch_size);
            for _ in 0..walk_batch_size {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                seeds.push(p_lo + (rng_state % p_span));
            }
            seed_batches.push(seeds);
        }
        let anchor_ts = vec![2_000_000_000i64; walk_batch_size];

        println!(
            "\n=== COLD-NVMe MULTI-ROOT WALK BENCHMARK (table=products, 1-step lowered copurchase, batch_size={walk_batch_size}, batches={walk_batches}, budget={budget}, threads={threads}, qd={qd}) ==="
        );
        type WalkBatchSig = (u64, u64, usize, Vec<(u32, u32, i64, u32)>);
        let mut ref_walk_sigs: Option<Vec<WalkBatchSig>> = None;

        for mode in [IoMode::Mmap, IoMode::IoUring, IoMode::DirectIoUring] {
            let engine = DiskGraphEngine::load_with_io_config(
                comb_path,
                Some(11),
                Some(threads),
                IoConfig {
                    feature_io: mode,
                    walk_io: mode,
                    qd,
                },
            )
            .unwrap();

            let make_walk_req = |seeds: &[u64]| BatchSamplingRequest {
                dataset_id: diskgraph_core::dataset::DatasetId::nil(),
                seed_nodes: [("products".to_string(), seeds.to_vec())].into(),
                seed_timestamps: Some([("products".to_string(), anchor_ts[..seeds.len()].to_vec())].into()),
                seed_timestamp_unit: diskgraph_core::time::TimeUnit::Seconds,
                plan: SamplingPlan {
                    layers: vec![LayerSpec {
                        walks: vec![WalkSpec {
                            name: "cp".into(),
                            paths: vec![
                                vec!["edge_copurchase_src_to_dst".into()],
                                vec!["edge_copurchase_dst_to_src".into()],
                            ],
                            keep: [("products".into(), 20)].into(),
                            restart: 0.30,
                            budget,
                            clocks: [("copurchase".into(), "at".into())].into(),
                        }],
                        fanouts: HashMap::new(),
                        default_fanout: None,
                    }],
                },
                flags: SamplingFlags {
                    replace: false,
                    directed: true,
                    disjoint: false,
                    return_edge_id: false,
                    adaptive: false,
                    fused_feature_fetching: false,
                    swap_edge_direction: false,
                },
            };

            // Warm pool + rings once.
            {
                let mut st = diskgraph_engine::state::SamplingState::new();
                let mut out = InMemoryOutput::new();
                engine
                    .sample(&make_walk_req(&seed_batches[0][..32]), &mut st, &mut out)
                    .unwrap();
            }

            let mut total_elapsed = 0.0f64;
            let mut total_nvme_ios = 0u64;
            let mut total_pushes = 0u64;
            let mut batch_ms = Vec::with_capacity(walk_batches);
            let mut total_pages = 0usize;
            let mut sigs = Vec::with_capacity(walk_batches);
            let pool = StatePool::new();

            for seeds in &seed_batches {
                let (pre_res, tot_p) =
                    evict_and_check_table_file(&engine, comb_path, "products", EDGES_FILENAME);
                assert_eq!(pre_res, 0, "products/edges.bin not cold before walk batch: {pre_res}/{tot_p}");
                total_pages = tot_p;

                let req = make_walk_req(seeds);
                let mut st = pool.acquire();
                let mut out = InMemoryOutput::new();

                let io_before = read_nvme_reads_completed(&nvme_dev);
                let t0 = Instant::now();
                engine.sample(&req, &mut st, &mut out).unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let io_after = read_nvme_reads_completed(&nvme_dev);

                total_elapsed += dt;
                total_nvme_ios += io_after.saturating_sub(io_before);
                total_pushes += st.stats.walk_pushes;
                batch_ms.push(dt * 1000.0);

                let (_, we) = out.walk_edges.0.first().expect("expected walk_edges");
                let tuples: Vec<(u32, u32, i64, u32)> = (0..we.destination.len())
                    .map(|i| (we.source[i], we.destination[i], we.rank[i], we.score[i].to_bits()))
                    .collect();
                sigs.push((
                    st.stats.walk_pushes,
                    st.stats.walk_decoded_entries,
                    tuples.len(),
                    tuples,
                ));
            }
            let (post_res, _) = check_table_file_residency(comb_path, "products", EDGES_FILENAME);

            if let Some(expected) = &ref_walk_sigs {
                assert_eq!(expected, &sigs, "real-graph walk bit-exact mismatch for {mode:?}");
            } else {
                ref_walk_sigs = Some(sigs);
            }

            batch_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean_ms = (total_elapsed * 1000.0) / walk_batches as f64;
            let p50_ms = batch_ms[walk_batches / 2];
            let nvme_iops = total_nvme_ios as f64 / total_elapsed;
            let cache_pct = if total_pages > 0 {
                100.0 * post_res as f64 / total_pages as f64
            } else {
                0.0
            };
            println!(
                "  mode={mode:?}: mean={mean_ms:.2} ms/batch | p50={p50_ms:.2} ms/batch | nvme_iops={nvme_iops:.0} IOPS (total_nvme_reads={total_nvme_ios}, total_pushes={total_pushes}) | post_batch_page_cache={post_res}/{total_pages} ({cache_pct:.2}%)"
            );
            if mode == IoMode::DirectIoUring {
                assert_eq!(
                    post_res, 0,
                    "DirectIoUring walk polluted page cache with {post_res} pages"
                );
            }
        }
    }
}
