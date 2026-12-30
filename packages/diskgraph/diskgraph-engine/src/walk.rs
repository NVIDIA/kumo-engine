// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use diskgraph_core::indexed_time_range::{unclipped_bucket_end, IndexedTimeRange};
use diskgraph_index::reader::ShardReader;
use diskgraph_rowpack::{RowPackDecodeScratch, ValueRef};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

const WALK_CLOCK_UNSET: i64 = i64::MIN;
const WALK_CLOCK_NULL: i64 = i64::MIN + 1;
const MAX_CACHED_CLOCK_NODES_PER_SHARD: usize = 16_000_000;

#[derive(Default)]
struct WalkResult {
    hits: Vec<(Node, f32, u32)>,
    pushes: u64,
    decoded: u64,
    dest_clock_reads: u64,
}

type Node = (usize, u64);

struct Step {
    local_rel: u16,
    destination: usize,
    edge_time_range: Option<IndexedTimeRange>,
    dest_time_range: Option<IndexedTimeRange>,
    edge_clock_required: bool,
    sort_key_covers_dest_clock: bool,
}

pub(super) struct CompiledWalk {
    name: String,
    // Paths grouped by their starting table. Link rows are traversed internally.
    paths: HashMap<usize, Vec<Vec<Step>>>,
    keep: BTreeMap<usize, usize>,
    clocks: HashMap<usize, usize>,
    clock_caches: HashMap<usize, Arc<Vec<Vec<AtomicI64>>>>,
    has_edge_clock: bool,
    restart: f64,
    budget: u32,
}

impl CompiledWalk {
    pub(super) fn new(engine: &DiskGraphEngine, spec: &WalkSpec) -> Result<Self> {
        if spec.name.is_empty()
            || spec.paths.is_empty()
            || spec.keep.is_empty()
            || !(0.0 < spec.restart && spec.restart < 1.0)
            || 1.0 - spec.restart == 1.0
            || spec.budget == 0
        {
            return Err(EngineError::InvalidRequest(
                "invalid walk name, paths, quotas, restart or budget".into(),
            ));
        }
        let type_id =
            |name: &String| {
                engine.node_type_to_id.get(name).copied().ok_or_else(|| {
                    EngineError::InvalidRequest(format!("unknown walk table {name}"))
                })
            };
        let mut clocks = HashMap::new();
        let mut has_edge_clock = false;
        for (table, column) in &spec.clocks {
            if let Some(&id) = engine.node_type_to_id.get(table) {
                let index = engine.node_decoders[id]
                    .as_ref()
                    .and_then(|decoder| {
                        decoder
                            .context()
                            .columns
                            .iter()
                            .position(|col| &col.name == column)
                    })
                    .ok_or_else(|| {
                        EngineError::InvalidRequest(format!("unknown walk clock {table}.{column}"))
                    })?;
                clocks.insert(id, index);
            } else {
                let known_edge_table = engine
                    .walk_sort_keys
                    .iter()
                    .flatten()
                    .any(|sk| sk.timestamp.as_ref().is_some_and(|ts| &ts.table == table))
                    || engine
                        .rel_name_to_id
                        .contains_key(&format!("edge_{table}_src_to_dst"));
                if !known_edge_table {
                    return Err(EngineError::InvalidRequest(format!(
                        "unknown walk table {table}"
                    )));
                }
                let matching_clock = engine.walk_sort_keys.iter().flatten().any(|sk| {
                    sk.timestamp
                        .as_ref()
                        .is_some_and(|ts| &ts.table == table && &ts.column == column)
                });
                if !matching_clock {
                    return Err(EngineError::InvalidRequest(format!(
                        "unknown walk clock {table}.{column}"
                    )));
                }
                has_edge_clock = true;
            }
        }
        let mut paths = HashMap::<usize, Vec<Vec<Step>>>::new();
        for path in &spec.paths {
            if !(1..=2).contains(&path.len()) {
                return Err(EngineError::InvalidRequest(
                    "walk paths need one or two relations".into(),
                ));
            }
            let mut steps: Vec<Step> = Vec::new();
            let mut origin = 0;
            for name in path {
                let id = *engine.rel_name_to_id.get(name).ok_or_else(|| {
                    EngineError::InvalidRequest(format!("unknown walk relation {name}"))
                })?;
                let src = engine.relation_src_type[id];
                if let Some(prev) = steps.last() {
                    if prev.destination != src {
                        return Err(EngineError::InvalidRequest(format!(
                            "disconnected walk path {path:?}"
                        )));
                    }
                } else {
                    origin = src;
                }
                let destination = engine.relation_info[id];
                let table = &engine.id_to_node_type[destination];
                let sort_key = engine.walk_sort_keys.get(id).and_then(Option::as_ref);
                let dest_time_range = spec
                    .clocks
                    .get(table)
                    .and_then(|clock| IndexedTimeRange::matching(sort_key, table, clock));
                let mut edge_clock_required = false;
                let edge_time_range = sort_key
                    .and_then(|sk| sk.timestamp.as_ref())
                    .filter(|ts| &ts.table != table)
                    .and_then(|ts| {
                        if let Some(clock) = spec.clocks.get(&ts.table) {
                            edge_clock_required = true;
                            IndexedTimeRange::matching(sort_key, &ts.table, clock)
                        } else if !engine.node_type_to_id.contains_key(&ts.table) {
                            IndexedTimeRange::matching(sort_key, &ts.table, &ts.column)
                        } else {
                            None
                        }
                    });
                let sort_key_covers_dest_clock = edge_time_range.is_some()
                    && match spec.clocks.get(table) {
                        None => true,
                        Some(clock) => engine
                            .node_create_time_cols
                            .get(destination)
                            .and_then(Option::as_deref)
                            .is_some_and(|ct| ct == clock),
                    };
                let local_rel = engine.local_to_merged_rel[src]
                    .iter()
                    .position(|&v| usize::from(v) == id)
                    .ok_or_else(|| {
                        EngineError::InvalidRequest(format!("no local adjacency for {name}"))
                    })? as u16;
                steps.push(Step {
                    local_rel,
                    destination,
                    edge_time_range,
                    dest_time_range,
                    edge_clock_required,
                    sort_key_covers_dest_clock,
                });
            }
            paths.entry(origin).or_default().push(steps);
        }
        // Only allocate per-node clock caches for tables that may invoke
        // `walk_visible(dest)` during traversal. Tables checked solely for
        // `start` in `walk_hits` read their single origin row directly.
        let mut clock_caches = HashMap::new();
        if !clocks.is_empty() {
            let mut needs_cache: Vec<(usize, usize)> = Vec::new();
            for path_list in paths.values() {
                for steps in path_list {
                    for step in steps {
                        if !step.sort_key_covers_dest_clock {
                            if let Some(&col_idx) = clocks.get(&step.destination) {
                                if !needs_cache.iter().any(|&(id, _)| id == step.destination) {
                                    needs_cache.push((step.destination, col_idx));
                                }
                            }
                        }
                    }
                }
            }
            if !needs_cache.is_empty() {
                let mut guard = engine.walk_clock_cache.write();
                for (id, col_idx) in needs_cache {
                    let cache = guard
                        .entry((id, col_idx))
                        .or_insert_with(|| {
                            let shards = engine.readers[id]
                                .iter()
                                .map(|shard| {
                                    let count = shard.reader.header().nodes as usize;
                                    if count <= MAX_CACHED_CLOCK_NODES_PER_SHARD {
                                        (0..count)
                                            .map(|_| AtomicI64::new(WALK_CLOCK_UNSET))
                                            .collect()
                                    } else {
                                        Vec::new()
                                    }
                                })
                                .collect();
                            Arc::new(shards)
                        })
                        .clone();
                    clock_caches.insert(id, cache);
                }
            }
        }
        let mut keep = BTreeMap::new();
        for (table, &k) in &spec.keep {
            let id = type_id(table)?;
            if k == 0 || !paths.contains_key(&id) {
                return Err(EngineError::InvalidRequest(format!(
                    "invalid walk quota for {table}"
                )));
            }
            keep.insert(id, k);
        }
        Ok(Self {
            name: spec.name.clone(),
            paths,
            keep,
            clocks,
            clock_caches,
            has_edge_clock,
            restart: spec.restart,
            budget: spec.budget,
        })
    }
}

// The first max+1 neighbors suffice to establish that a node is below its
// push threshold. Keep that lower bound for hubs; materialize full lists only
// for nodes that can actually be pushed at this residual.
enum Degree {
    AtLeast(usize),
    Complete(Range<usize>),
}

struct PushNode {
    node: Node,
    degree: Degree,
    residual: f64,
    score: f64,
    queued: bool,
}

// Physical node IDs may be sparse. Intern only nodes reached by this root at
// its cutoff. Once decoded, adjacency and the FIFO use compact local positions.
#[derive(Default)]
struct PushWorkspace {
    positions: GxHashMap<Node, usize>,
    nodes: Vec<PushNode>,
    adjacent: Vec<usize>,
    queue: VecDeque<usize>,
    scratch_neighbors: Vec<Node>,
    candidates: Vec<(Node, f64)>,
}

impl PushWorkspace {
    fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.positions.clear();
        self.nodes.clear();
        self.adjacent.clear();
        self.queue.clear();
        self.scratch_neighbors.clear();
        self.candidates.clear();
    }

    fn position(&mut self, node: Node) -> usize {
        *self.positions.entry(node).or_insert_with(|| {
            let i = self.nodes.len();
            self.nodes.push(PushNode {
                node,
                degree: Degree::AtLeast(0),
                residual: 0.0,
                score: 0.0,
                queued: false,
            });
            i
        })
    }

    fn eligible(
        &mut self,
        i: usize,
        budget: u32,
        read: &mut impl FnMut(Node, usize, &mut Vec<Node>) -> Result<()>,
    ) -> Result<bool> {
        let state = &self.nodes[i];
        let node = state.node;
        let mass = state.residual;
        let threshold = |degree: usize| degree as f64 / f64::from(budget);
        match &state.degree {
            Degree::Complete(range) => {
                return Ok(!range.is_empty() && mass >= threshold(range.len()))
            }
            Degree::AtLeast(lower) if mass < threshold((*lower).max(1)) => return Ok(false),
            _ => {}
        }
        // One extra entry resolves floating-point rounding at integral thresholds.
        let limit = (mass * f64::from(budget)).ceil() as usize + 1;
        self.scratch_neighbors.clear();
        read(node, limit, &mut self.scratch_neighbors)?;
        let count = self.scratch_neighbors.len();
        if count >= limit {
            self.nodes[i].degree = Degree::AtLeast(count);
            return Ok(false);
        }
        self.scratch_neighbors.sort_unstable();
        let start = self.adjacent.len();
        for idx in 0..count {
            let neighbor = self.scratch_neighbors[idx];
            let dest = self.position(neighbor);
            self.adjacent.push(dest);
        }
        self.nodes[i].degree = Degree::Complete(start..self.adjacent.len());
        Ok(count > 0 && mass >= threshold(count))
    }
}

fn forward_push_into(
    work: &mut PushWorkspace,
    start: Node,
    restart: f64,
    budget: u32,
    mut read: impl FnMut(Node, usize, &mut Vec<Node>) -> Result<()>,
) -> Result<u64> {
    work.reset();
    let root = work.position(start);
    work.nodes[root].residual = 1.0;
    if !work.eligible(root, budget, &mut read)? {
        work.nodes.clear();
        return Ok(0);
    }
    work.queue.push_back(root);
    let mut pushes = 0;
    while let Some(i) = work.queue.pop_front() {
        pushes += 1;
        let state = &mut work.nodes[i];
        state.queued = false;
        let mass = std::mem::take(&mut state.residual);
        state.score += restart * mass;
        let Degree::Complete(range) = &state.degree else {
            unreachable!()
        };
        let share = (1.0 - restart) * mass / range.len() as f64;
        for edge in range.clone() {
            let dest = work.adjacent[edge];
            work.nodes[dest].residual += share;
            if !work.nodes[dest].queued && work.eligible(dest, budget, &mut read)? {
                work.nodes[dest].queued = true;
                work.queue.push_back(dest);
            }
        }
    }
    Ok(pushes)
}

#[cfg(test)]
fn forward_push(
    start: Node,
    restart: f64,
    budget: u32,
    mut read: impl FnMut(Node, usize) -> Result<Vec<Node>>,
) -> Result<(Vec<(Node, f64)>, u64)> {
    let mut work = PushWorkspace::new();
    let pushes = forward_push_into(&mut work, start, restart, budget, |node, limit, out| {
        *out = read(node, limit)?;
        Ok(())
    })?;
    let scores = work
        .nodes
        .into_iter()
        .filter(|n| n.score > 0.0)
        .map(|n| (n.node, n.score))
        .collect();
    Ok((scores, pushes))
}

impl DiskGraphEngine {
    fn walk_shard(&self, (table, id): Node) -> Result<(usize, &ShardReader, u64)> {
        let shards = &self.readers[table];
        let shard_idx = self.find_shard(shards, id)?;
        let shard = &shards[shard_idx];
        Ok((shard_idx, &shard.reader, id - shard.min_id))
    }

    fn walk_visible(
        &self,
        node: Node,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        scratch: &mut RowPackDecodeScratch,
        feature_reads: Option<&mut u64>,
    ) -> Result<bool> {
        let Some(&column) = walk.clocks.get(&node.0) else {
            return Ok(true);
        };
        let anchor = anchor.ok_or_else(|| {
            EngineError::InvalidRequest("clocked walk needs a seed timestamp".into())
        })?;
        let (shard_idx, reader, local_id) = self.walk_shard(node)?;
        let cache_slot = walk
            .clock_caches
            .get(&node.0)
            .and_then(|shards| shards.get(shard_idx))
            .and_then(|slots| slots.get(local_id as usize));
        if let Some(slot) = cache_slot {
            let cached = slot.load(Relaxed);
            if cached != WALK_CLOCK_UNSET {
                return Ok(cached != WALK_CLOCK_NULL && cached <= anchor);
            }
        }
        if let Some(counter) = feature_reads {
            *counter += 1;
        }
        let row = reader
            .features_for_node(local_id)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?
            .ok_or_else(|| EngineError::DataCorruption("walk row clock is unavailable".into()))?;
        let decoder = self.node_decoders[node.0].as_ref().unwrap();
        let value = decoder
            .decode_column_value(decoder.row_or_null(row), column, scratch)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?;
        let time = match value {
            ValueRef::Timestamp(ts) => ts,
            ValueRef::Date(days) => convert_trunc(days.into(), TimeUnit::Days, self.timestamp_unit),
            ValueRef::Int64(v) => convert_trunc(v, TimeUnit::Seconds, self.timestamp_unit),
            ValueRef::Int32(v) => {
                convert_trunc(i64::from(v), TimeUnit::Seconds, self.timestamp_unit)
            }
            ValueRef::Null => {
                if let Some(slot) = cache_slot {
                    slot.store(WALK_CLOCK_NULL, Relaxed);
                }
                return Ok(false);
            }
            _ => {
                return Err(EngineError::InvalidRequest(
                    "walk clock is not a date, timestamp or integer".into(),
                ))
            }
        };
        if let Some(slot) = cache_slot {
            if time != WALK_CLOCK_UNSET && time != WALK_CLOCK_NULL {
                slot.store(time, Relaxed);
            }
        }
        Ok(time <= anchor)
    }

    // Return true to continue, false when the caller has established its degree limit.
    // Each recursive hop shares the walk settings, decode scratch and work counter.
    #[allow(clippy::too_many_arguments)]
    fn walk_path(
        &self,
        node: Node,
        path: &[Step],
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        scratch: &mut RowPackDecodeScratch,
        decoded: &mut u64,
        dest_clock_reads: &mut u64,
        found: &mut impl FnMut(Node) -> bool,
    ) -> Result<bool> {
        let step = &path[0];
        let (_, reader, local_id) = self.walk_shard(node)?;
        let Some(segment) = reader
            .relation_segment_for_node(local_id, step.local_rel)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?
        else {
            return Ok(true);
        };
        let segment_len = segment.count as usize;
        if step.edge_clock_required && anchor.is_none() && segment_len > 0 {
            return Err(EngineError::InvalidRequest(
                "clocked walk needs a seed timestamp".into(),
            ));
        }
        let keys = EdgeUnpacker::new(segment.data, &segment.layout);
        let active_range = step.edge_time_range.as_ref().or(step.dest_time_range.as_ref());
        let ranges = match (active_range, anchor) {
            (Some(clock), Some(at)) => {
                clock.candidate_ranges(segment_len, None, Some(at), |i| keys.key_at(i))
            }
            _ => [0..segment_len, 0..0, 0..0],
        };
        for (range_idx, range) in ranges.into_iter().enumerate() {
            if range.is_empty() {
                continue;
            }
            let mut edges = EdgeUnpacker::new(segment.data, &segment.layout);
            edges.advance(range.start);
            let mut remaining = range.len();
            while remaining > 0 {
                let mut ids = [0; 32];
                let mut sort_keys = [0; 32];
                let take = remaining.min(ids.len());
                let n = edges.unpack_batch(&mut ids[..take], &mut sort_keys[..take]);
                *decoded += n as u64;
                if n != take {
                    return Err(EngineError::DataCorruption(
                        "walk adjacency length mismatch".into(),
                    ));
                }
                for (&id, &key) in ids[..n].iter().zip(&sort_keys[..n]) {
                    let dest = (step.destination, id);
                    if cutoff.is_some_and(|c| c.type_id == dest.0 && !c.visible(id)) {
                        continue;
                    }
                    if let Some((edge_tr, at)) = step.edge_time_range.as_ref().zip(anchor) {
                        let edge_visible = match unclipped_bucket_end(edge_tr.decoder(), key) {
                            Some(end) => end <= at,
                            None => {
                                // Edge-table ingest drops null clocks. range_idx == 2 holds
                                // floor-clipped timestamps; range_idx == 0 holds ceiling-clipped.
                                range_idx == 2
                                    && edge_tr
                                        .decoder()
                                        .decode(u64::MAX)
                                        .0
                                        .is_some_and(|ceil| -ceil <= at)
                            }
                        };
                        if !edge_visible {
                            continue;
                        }
                    } else if step.edge_clock_required {
                        return Err(EngineError::InvalidRequest(
                            "clocked walk needs a seed timestamp".into(),
                        ));
                    }
                    // A non-sentinel upper bucket endpoint at or before the
                    // anchor proves destination visibility, including for a coarse index.
                    // When `sort_key_covers_dest_clock` is true, ingest encoded
                    // `max(edge.at, dest.create_time)` into the edge sort key (and dropped
                    // edges with NULL dest.create_time), so passing `edge_visible` above
                    // already proves destination visibility without reading `features.bin`.
                    let dest_indexed_visible = (step.sort_key_covers_dest_clock
                        && anchor.is_some())
                        || step
                            .dest_time_range
                            .as_ref()
                            .and_then(|r| unclipped_bucket_end(r.decoder(), key))
                            .zip(anchor)
                            .is_some_and(|(end, at)| end <= at);
                    if !dest_indexed_visible
                        && !self.walk_visible(dest, walk, anchor, scratch, Some(dest_clock_reads))?
                    {
                        continue;
                    }
                    let more = if path.len() == 1 {
                        found(dest)
                    } else {
                        self.walk_path(
                            dest,
                            &path[1..],
                            walk,
                            anchor,
                            cutoff,
                            scratch,
                            decoded,
                            dest_clock_reads,
                            found,
                        )?
                    };
                    if !more {
                        return Ok(false);
                    }
                }
                remaining -= n;
            }
        }
        Ok(true)
    }

    fn walk_hits(
        &self,
        start: Node,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        work: &mut PushWorkspace,
        scratch: &mut RowPackDecodeScratch,
    ) -> Result<WalkResult> {
        if walk.has_edge_clock && anchor.is_none() {
            return Err(EngineError::InvalidRequest(
                "clocked walk needs a seed timestamp".into(),
            ));
        }
        if !self.walk_visible(start, walk, anchor, scratch, None)? {
            return Ok(WalkResult::default());
        }
        let mut decoded = 0;
        let mut dest_clock_reads = 0;
        let pushes = forward_push_into(
            work,
            start,
            walk.restart,
            walk.budget,
            |node, limit, values| {
                for path in walk.paths.get(&node.0).into_iter().flatten() {
                    if !self.walk_path(
                        node,
                        path,
                        walk,
                        anchor,
                        cutoff,
                        scratch,
                        &mut decoded,
                        &mut dest_clock_reads,
                        &mut |x| {
                            values.push(x);
                            values.len() < limit
                        },
                    )? {
                        break;
                    }
                }
                Ok(())
            },
        )?;
        let cmp =
            |a: &(Node, f64), b: &(Node, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        let mut hits = Vec::new();
        for (&table, &k) in &walk.keep {
            work.candidates.clear();
            for state in &work.nodes {
                if state.node.0 == table && state.score > 0.0 && state.node != start {
                    work.candidates.push((state.node, state.score));
                }
            }
            if work.candidates.is_empty() {
                continue;
            }
            if work.candidates.len() > k {
                work.candidates.select_nth_unstable_by(k, cmp);
                work.candidates.truncate(k);
            }
            work.candidates.sort_unstable_by(cmp);
            hits.extend(
                work.candidates
                    .iter()
                    .enumerate()
                    .map(|(rank, &(node, score))| (node, score as f32, rank as u32)),
            );
        }
        Ok(WalkResult {
            hits,
            pushes,
            decoded,
            dest_clock_reads,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_walks(
        &self,
        layer: usize,
        walks: &[CompiledWalk],
        frontier: &[(usize, Vec<NodeRecord>)],
        anchors: &[Option<&[i64]>],
        state: &mut SamplingState,
        output: &mut impl OutputHandler,
        cutoff: Option<&NodeCutoff<'_>>,
        fused: bool,
    ) -> Result<()> {
        let mut jobs = Vec::new();
        for (table, nodes) in frontier {
            for origin in nodes {
                for walk in walks {
                    if walk.paths.contains_key(table) {
                        jobs.push((*table, origin, walk));
                    }
                }
            }
        }
        let batches = self.thread_pool.install(|| {
            jobs.par_iter()
                .map_init(
                    || (PushWorkspace::new(), RowPackDecodeScratch::default()),
                    |(work, scratch), (table, origin, walk)| {
                        let at = anchors
                            .get(origin.seed_type_id as usize)
                            .copied()
                            .flatten()
                            .and_then(|a| a.get(origin.seed_index as usize))
                            .copied();
                        self.walk_hits((*table, origin.global_id), walk, at, cutoff, work, scratch)
                    },
                )
                .collect::<Result<Vec<_>>>()
        })?;
        for ((source, origin, walk), result) in jobs.into_iter().zip(batches) {
            state.stats.walk_pushes += result.pushes;
            state.stats.walk_decoded_entries += result.decoded;
            state.stats.walk_dest_clock_reads += result.dest_clock_reads;
            state.stats.total_edges += result.hits.len() as u64;
            for ((table, id), score, rank) in result.hits {
                let key = LookupKey {
                    seed_type_id: origin.seed_type_id,
                    seed_index: origin.seed_index,
                    global_id: id,
                };
                let ts = state.type_states.entry(table).or_default();
                let local = ts.nodes.len() as u32;
                let entry = if self.per_seed_recording(fused) {
                    let slot = (state.seed_slot_base[origin.seed_type_id as usize]
                        + origin.seed_index) as usize;
                    state.seed_maps[slot]
                        .entry(node_key(table, id))
                        .or_insert(local)
                } else {
                    ts.index_map.entry(key).or_insert(local)
                };
                let destination = *entry;
                if let Some(frontier) = &mut state.walk_frontier {
                    frontier.push((table, destination));
                }
                if destination == local {
                    let record = NodeRecord {
                        global_id: id,
                        local_id: local,
                        seed_index: origin.seed_index,
                        seed_type_id: origin.seed_type_id,
                    };
                    ts.nodes.push(record);
                    ts.next_frontier.push(record);
                    state.stats.record_node(layer + 1, table);
                }
                output.handle_walk_edge(
                    &walk.name,
                    &self.id_to_node_type[source],
                    &self.id_to_node_type[table],
                    origin.local_id,
                    destination,
                    score,
                    rank,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_pair_converges_to_geometric_series() {
        let a = (0, 1);
        let b = (1, 1);
        let (scores, _) = forward_push(a, 0.25, 100_000, |n, _| {
            Ok(vec![if n == a { b } else { a }])
        })
        .unwrap();
        let scores: HashMap<_, _> = scores.into_iter().collect();
        assert!((scores[&a] - 1.0 / 1.75).abs() < 1e-5);
        assert!((scores[&b] - 0.75 / 1.75).abs() < 1e-5);
    }

    #[test]
    fn high_degree_checks_stop_and_isolates_terminate() {
        let a = (0, 0);
        assert!(forward_push(a, 0.25, 5, |_, limit| {
            assert_eq!(limit, 6);
            Ok(vec![a; limit])
        })
        .unwrap()
        .0
        .is_empty());
        assert!(forward_push(a, 0.25, 5, |_, _| Ok(Vec::new()))
            .unwrap()
            .0
            .is_empty());
    }

    #[test]
    fn push_workspace_reset_preserves_capacities_and_matches_fresh_runs() {
        let mut work = PushWorkspace::new();
        let a = (0, 1);
        let b = (0, 2);
        let c = (0, 3);
        let pushes = forward_push_into(&mut work, a, 0.35, 2_000, |n, _, out| {
            if n == a {
                out.extend([b, c]);
            } else {
                out.push(a);
            }
            Ok(())
        })
        .unwrap();
        assert!(pushes > 0);
        let first_scores: HashMap<_, _> = work
            .nodes
            .iter()
            .filter(|s| s.score > 0.0)
            .map(|s| (s.node, s.score))
            .collect();
        let pos_cap = work.positions.capacity();
        let nodes_cap = work.nodes.capacity();
        let adj_cap = work.adjacent.capacity();
        let queue_cap = work.queue.capacity();
        let neigh_cap = work.scratch_neighbors.capacity();
        assert!(pos_cap >= 3 && nodes_cap >= 3 && adj_cap >= 4 && queue_cap >= 1 && neigh_cap >= 2);

        work.reset();
        assert!(work.positions.is_empty());
        assert!(work.nodes.is_empty());
        assert!(work.adjacent.is_empty());
        assert!(work.queue.is_empty());
        assert!(work.scratch_neighbors.is_empty());
        assert_eq!(work.positions.capacity(), pos_cap);
        assert_eq!(work.nodes.capacity(), nodes_cap);
        assert_eq!(work.adjacent.capacity(), adj_cap);
        assert_eq!(work.queue.capacity(), queue_cap);
        assert_eq!(work.scratch_neighbors.capacity(), neigh_cap);

        let pushes_reused = forward_push_into(&mut work, a, 0.35, 2_000, |n, _, out| {
            if n == a {
                out.extend([b, c]);
            } else {
                out.push(a);
            }
            Ok(())
        })
        .unwrap();
        let reused_scores: HashMap<_, _> = work
            .nodes
            .iter()
            .filter(|s| s.score > 0.0)
            .map(|s| (s.node, s.score))
            .collect();
        assert_eq!(pushes_reused, pushes);
        assert_eq!(reused_scores, first_scores);
    }
}
