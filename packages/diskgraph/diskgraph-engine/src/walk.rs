// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use diskgraph_core::indexed_time_range::{unclipped_bucket_end, IndexedTimeRange};
use diskgraph_index::io_uring_io::{
    with_thread_uring_reader, IoMode, IoUringBatchReader, ReadReq,
};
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

fn collect_walk_hits(
    start: Node,
    walk: &CompiledWalk,
    work: &mut PushWorkspace,
    pushes: u64,
    decoded: u64,
    dest_clock_reads: u64,
) -> WalkResult {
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
    WalkResult {
        hits,
        pushes,
        decoded,
        dest_clock_reads,
    }
}

#[derive(Clone, Copy)]
enum ProbeResume {
    InitRoot,
    Relax {
        next_edge: usize,
        range_end: usize,
        share: f64,
    },
}

enum PreparedProbe {
    Immediate(bool),
    Deferred {
        shard_idx: usize,
        offset: u64,
        len: usize,
    },
}

enum SlotPhase<'a> {
    Idle,
    NeedProbe {
        job_local_idx: usize,
        start: Node,
        walk: &'a CompiledWalk,
        anchor: Option<i64>,
        cand_idx: usize,
        cand_shard_idx: usize,
        cand_offset: u64,
        cand_len: usize,
        resume: ProbeResume,
    },
}

struct WaveRootSlot<'a> {
    work: PushWorkspace,
    pushes: u64,
    decoded: u64,
    dest_clock_reads: u64,
    phase: SlotPhase<'a>,
}

impl Default for WaveRootSlot<'_> {
    fn default() -> Self {
        Self {
            work: PushWorkspace::new(),
            pushes: 0,
            decoded: 0,
            dest_clock_reads: 0,
            phase: SlotPhase::Idle,
        }
    }
}

struct WaveWorkerScratch {
    workspaces: Vec<PushWorkspace>,
    decode_scratch: RowPackDecodeScratch,
    uring: IoUringBatchReader,
    wave_reqs: Vec<ReadReq>,
    wave_copy_buf: Vec<u8>,
    wave_copy_spans: Vec<(usize, usize)>,
    hop1_reqs: Vec<ReadReq>,
    hop1_copy_buf: Vec<u8>,
    hop1_copy_spans: Vec<(usize, usize)>,
}

struct TwoStepUringCtx<'a> {
    uring: &'a mut IoUringBatchReader,
    direct: bool,
    hop1_reqs: &'a mut Vec<ReadReq>,
    hop1_copy_buf: &'a mut Vec<u8>,
    hop1_copy_spans: &'a mut Vec<(usize, usize)>,
}

impl WaveWorkerScratch {
    fn new(qd: usize, wave_width: usize) -> Self {
        Self {
            workspaces: (0..wave_width).map(|_| PushWorkspace::new()).collect(),
            decode_scratch: RowPackDecodeScratch::default(),
            uring: IoUringBatchReader::new(qd.max(wave_width)),
            wave_reqs: Vec::with_capacity(wave_width),
            wave_copy_buf: Vec::new(),
            wave_copy_spans: Vec::with_capacity(wave_width),
            hop1_reqs: Vec::with_capacity(32),
            hop1_copy_buf: Vec::new(),
            hop1_copy_spans: Vec::with_capacity(32),
        }
    }
}

impl DiskGraphEngine {
    fn walk_shard(&self, (table, id): Node) -> Result<(usize, &ShardReader, u64)> {
        let shards = &self.readers[table];
        let shard_idx = self.find_shard(shards, id)?;
        let shard = &shards[shard_idx];
        Ok((shard_idx, &shard.reader, id - shard.min_id))
    }

    fn walk_uring_config(&self) -> Option<(usize, bool)> {
        let mut qd = None;
        let mut direct = false;
        for table_shards in &self.readers {
            for shard in table_shards {
                if shard.reader.walk_io_mode() != IoMode::Mmap
                    && shard.reader.edges_raw_fd().is_some()
                {
                    qd.get_or_insert_with(|| shard.reader.io_uring_qd());
                    direct |= shard.reader.is_edges_direct_io();
                } else {
                    return None;
                }
            }
        }
        qd.map(|q| (q, direct))
    }

    fn decode_walk_clock_row(
        &self,
        table: usize,
        column: usize,
        row: &[u8],
        scratch: &mut RowPackDecodeScratch,
    ) -> Result<Option<i64>> {
        let decoder = self.node_decoders[table].as_ref().unwrap();
        let value = decoder
            .decode_column_value(decoder.row_or_null(row), column, scratch)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?;
        let time = match value {
            ValueRef::Timestamp(ts) => Some(ts),
            ValueRef::Date(days) => {
                Some(convert_trunc(days.into(), TimeUnit::Days, self.timestamp_unit))
            }
            ValueRef::Int64(v) => Some(convert_trunc(v, TimeUnit::Seconds, self.timestamp_unit)),
            ValueRef::Int32(v) => {
                Some(convert_trunc(i64::from(v), TimeUnit::Seconds, self.timestamp_unit))
            }
            ValueRef::Null => None,
            _ => {
                return Err(EngineError::InvalidRequest(
                    "walk clock is not a date, timestamp or integer".into(),
                ))
            }
        };
        Ok(time)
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
        let decoded_time = if reader.has_separate_features()
            && reader.feature_io_mode() != IoMode::Mmap
            && reader.features_raw_fd().is_some()
        {
            let (offset, len) = reader
                .feature_span(local_id)
                .map_err(|e| EngineError::DataCorruption(e.to_string()))?
                .ok_or_else(|| {
                    EngineError::DataCorruption("walk row clock is unavailable".into())
                })?;
            let fd = reader.features_raw_fd().unwrap();
            let direct = reader.is_features_direct_io();
            let qd = reader.io_uring_qd();
            with_thread_uring_reader(qd, |uring| {
                let req = [ReadReq {
                    fd,
                    offset,
                    len,
                    user_idx: 0,
                }];
                let slices = uring.read_batch(&req, direct).map_err(EngineError::Io)?;
                Ok(self.decode_walk_clock_row(node.0, column, slices.get(0), scratch)?)
            })
            .map_err(|e| match e.downcast::<EngineError>() {
                Ok(engine_err) => engine_err,
                Err(other) => EngineError::Internal(other.to_string()),
            })?
        } else {
            let row = reader
                .features_for_node(local_id)
                .map_err(|e| EngineError::DataCorruption(e.to_string()))?
                .ok_or_else(|| {
                    EngineError::DataCorruption("walk row clock is unavailable".into())
                })?;
            self.decode_walk_clock_row(node.0, column, row, scratch)?
        };
        let Some(time) = decoded_time else {
            if let Some(slot) = cache_slot {
                slot.store(WALK_CLOCK_NULL, Relaxed);
            }
            return Ok(false);
        };
        if let Some(slot) = cache_slot {
            if time != WALK_CLOCK_UNSET && time != WALK_CLOCK_NULL {
                slot.store(time, Relaxed);
            }
        }
        Ok(time <= anchor)
    }

    #[inline]
    fn edge_passes_step_filters(
        step: &Step,
        range_idx: usize,
        id: u64,
        key: u64,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
    ) -> Result<Option<(Node, bool)>> {
        let dest = (step.destination, id);
        if cutoff.is_some_and(|c| c.type_id == dest.0 && !c.visible(id)) {
            return Ok(None);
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
                return Ok(None);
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
        let dest_indexed_visible = (step.sort_key_covers_dest_clock && anchor.is_some())
            || step
                .dest_time_range
                .as_ref()
                .and_then(|r| unclipped_bucket_end(r.decoder(), key))
                .zip(anchor)
                .is_some_and(|(end, at)| end <= at);
        Ok(Some((dest, dest_indexed_visible)))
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
                    let Some((dest, dest_indexed_visible)) =
                        Self::edge_passes_step_filters(step, range_idx, id, key, anchor, cutoff)?
                    else {
                        continue;
                    };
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

    #[allow(clippy::too_many_arguments)]
    fn walk_path_one_step_raw(
        &self,
        reader: &ShardReader,
        raw: &[u8],
        step: &Step,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        scratch: &mut RowPackDecodeScratch,
        decoded: &mut u64,
        dest_clock_reads: &mut u64,
        found: &mut impl FnMut(Node) -> bool,
    ) -> Result<bool> {
        let Some(segment) = reader
            .relation_segment_from_raw(raw, step.local_rel)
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
                    let Some((dest, dest_indexed_visible)) =
                        Self::edge_passes_step_filters(step, range_idx, id, key, anchor, cutoff)?
                    else {
                        continue;
                    };
                    if !dest_indexed_visible
                        && !self.walk_visible(dest, walk, anchor, scratch, Some(dest_clock_reads))?
                    {
                        continue;
                    }
                    if !found(dest) {
                        return Ok(false);
                    }
                }
                remaining -= n;
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_path_two_step_raw(
        &self,
        reader: &ShardReader,
        hop0_raw: &[u8],
        path: &[Step],
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        scratch: &mut RowPackDecodeScratch,
        uring: &mut IoUringBatchReader,
        direct: bool,
        hop1_reqs: &mut Vec<ReadReq>,
        hop1_copy_buf: &mut Vec<u8>,
        hop1_copy_spans: &mut Vec<(usize, usize)>,
        decoded: &mut u64,
        dest_clock_reads: &mut u64,
        found: &mut impl FnMut(Node) -> bool,
    ) -> Result<bool> {
        debug_assert_eq!(path.len(), 2);
        let step0 = &path[0];
        let step1 = &path[1];
        let Some(segment) = reader
            .relation_segment_from_raw(hop0_raw, step0.local_rel)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?
        else {
            return Ok(true);
        };
        let segment_len = segment.count as usize;
        if step0.edge_clock_required && anchor.is_none() && segment_len > 0 {
            return Err(EngineError::InvalidRequest(
                "clocked walk needs a seed timestamp".into(),
            ));
        }
        let keys = EdgeUnpacker::new(segment.data, &segment.layout);
        let active_range = step0.edge_time_range.as_ref().or(step0.dest_time_range.as_ref());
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

                let mut cands: [(Node, bool, usize); 32] = [((0, 0), false, 0); 32];
                let mut cand_count = 0usize;
                hop1_reqs.clear();
                for (&id, &key) in ids[..n].iter().zip(&sort_keys[..n]) {
                    let Some((dest, dest_indexed_visible)) =
                        Self::edge_passes_step_filters(step0, range_idx, id, key, anchor, cutoff)?
                    else {
                        continue;
                    };
                    let (mid_shard_idx, mid_reader, mid_local_id) = self.walk_shard(dest)?;
                    let (offset, len) = mid_reader
                        .topology_span(mid_local_id)
                        .map_err(|e| EngineError::DataCorruption(e.to_string()))?
                        .unwrap_or((0, 0));
                    let fd = mid_reader.edges_raw_fd().ok_or_else(|| {
                        EngineError::Internal("missing edges_fd for walk io_uring".into())
                    })?;
                    let slot = cand_count;
                    cands[slot] = (dest, dest_indexed_visible, mid_shard_idx);
                    cand_count += 1;
                    if len > 0 {
                        hop1_reqs.push(ReadReq {
                            fd,
                            offset,
                            len,
                            user_idx: slot,
                        });
                    }
                }

                if cand_count == 0 {
                    remaining -= n;
                    continue;
                }

                hop1_reqs.sort_unstable_by_key(|r| (r.fd, r.offset));
                hop1_copy_buf.clear();
                hop1_copy_spans.clear();
                hop1_copy_spans.resize(cand_count, (0, 0));
                if !hop1_reqs.is_empty() {
                    let slices = uring.read_batch(hop1_reqs, direct).map_err(EngineError::Io)?;
                    for (slot, span_out) in
                        hop1_copy_spans.iter_mut().enumerate().take(cand_count)
                    {
                        let s = if slot < slices.len() {
                            slices.get(slot)
                        } else {
                            &[]
                        };
                        let start = hop1_copy_buf.len();
                        hop1_copy_buf.extend_from_slice(s);
                        *span_out = (start, s.len());
                    }
                }

                for slot in 0..cand_count {
                    let (dest, dest_indexed_visible, mid_shard_idx) = cands[slot];
                    if !dest_indexed_visible
                        && !self.walk_visible(dest, walk, anchor, scratch, Some(dest_clock_reads))?
                    {
                        continue;
                    }
                    let (off, len) = hop1_copy_spans[slot];
                    let mid_raw = &hop1_copy_buf[off..off + len];
                    let mid_reader = &self.readers[dest.0][mid_shard_idx].reader;
                    if !self.walk_path_one_step_raw(
                        mid_reader,
                        mid_raw,
                        step1,
                        walk,
                        anchor,
                        cutoff,
                        scratch,
                        decoded,
                        dest_clock_reads,
                        found,
                    )? {
                        return Ok(false);
                    }
                }
                remaining -= n;
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_probe_from_raw(
        &self,
        work: &mut PushWorkspace,
        decoded: &mut u64,
        dest_clock_reads: &mut u64,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        cand_idx: usize,
        cand_shard_idx: usize,
        raw: &[u8],
        scratch: &mut RowPackDecodeScratch,
        mut two_step_ctx: Option<TwoStepUringCtx<'_>>,
    ) -> Result<bool> {
        let cand_node = work.nodes[cand_idx].node;
        let mass = work.nodes[cand_idx].residual;
        let threshold = |degree: usize| degree as f64 / f64::from(walk.budget);
        let limit = (mass * f64::from(walk.budget)).ceil() as usize + 1;
        work.scratch_neighbors.clear();

        let reader = &self.readers[cand_node.0][cand_shard_idx].reader;
        if raw.is_empty() {
            if let Some(paths) = walk.paths.get(&cand_node.0) {
                for path in paths {
                    reader
                        .relation_segment_from_raw(raw, path[0].local_rel)
                        .map_err(|e| EngineError::DataCorruption(e.to_string()))?;
                }
            }
            let empty_at = work.adjacent.len();
            work.nodes[cand_idx].degree = Degree::Complete(empty_at..empty_at);
            return Ok(false);
        }
        if let Some(paths) = walk.paths.get(&cand_node.0) {
            for path in paths {
                let cont = if path.len() == 1 {
                    self.walk_path_one_step_raw(
                        reader,
                        raw,
                        &path[0],
                        walk,
                        anchor,
                        cutoff,
                        scratch,
                        decoded,
                        dest_clock_reads,
                        &mut |x| {
                            work.scratch_neighbors.push(x);
                            work.scratch_neighbors.len() < limit
                        },
                    )?
                } else {
                    let ctx = two_step_ctx.as_mut().ok_or_else(|| {
                        EngineError::Internal("missing two-step io_uring context".into())
                    })?;
                    self.walk_path_two_step_raw(
                        reader,
                        raw,
                        path,
                        walk,
                        anchor,
                        cutoff,
                        scratch,
                        ctx.uring,
                        ctx.direct,
                        ctx.hop1_reqs,
                        ctx.hop1_copy_buf,
                        ctx.hop1_copy_spans,
                        decoded,
                        dest_clock_reads,
                        &mut |x| {
                            work.scratch_neighbors.push(x);
                            work.scratch_neighbors.len() < limit
                        },
                    )?
                };
                if !cont {
                    break;
                }
            }
        }

        let count = work.scratch_neighbors.len();
        if count >= limit {
            work.nodes[cand_idx].degree = Degree::AtLeast(count);
            return Ok(false);
        }
        work.scratch_neighbors.sort_unstable();
        let start = work.adjacent.len();
        for idx in 0..count {
            let neighbor = work.scratch_neighbors[idx];
            let dest = work.position(neighbor);
            work.adjacent.push(dest);
        }
        work.nodes[cand_idx].degree = Degree::Complete(start..work.adjacent.len());
        Ok(count > 0 && mass >= threshold(count))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_probe(
        &self,
        work: &mut PushWorkspace,
        decoded: &mut u64,
        dest_clock_reads: &mut u64,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        cand_idx: usize,
        scratch: &mut RowPackDecodeScratch,
    ) -> Result<PreparedProbe> {
        let cand_node = work.nodes[cand_idx].node;
        if !walk.paths.contains_key(&cand_node.0) {
            let empty_at = work.adjacent.len();
            work.nodes[cand_idx].degree = Degree::Complete(empty_at..empty_at);
            return Ok(PreparedProbe::Immediate(false));
        }
        let (shard_idx, reader, local_id) = self.walk_shard(cand_node)?;
        let (offset, len) = reader
            .topology_span(local_id)
            .map_err(|e| EngineError::DataCorruption(e.to_string()))?
            .unwrap_or((0, 0));
        if len == 0 {
            let eligible = self.finish_probe_from_raw(
                work,
                decoded,
                dest_clock_reads,
                walk,
                anchor,
                cutoff,
                cand_idx,
                shard_idx,
                &[],
                scratch,
                None,
            )?;
            return Ok(PreparedProbe::Immediate(eligible));
        }
        Ok(PreparedProbe::Deferred {
            shard_idx,
            offset,
            len,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn relax_and_advance_in_ram<'a>(
        &self,
        slot: &mut WaveRootSlot<'a>,
        job_local_idx: usize,
        start: Node,
        walk: &'a CompiledWalk,
        anchor: Option<i64>,
        cutoff: Option<&NodeCutoff<'_>>,
        mut next_edge: usize,
        mut range_end: usize,
        mut share: f64,
        scratch: &mut RowPackDecodeScratch,
        results: &mut [WalkResult],
    ) -> Result<()> {
        let threshold = |degree: usize| degree as f64 / f64::from(walk.budget);
        loop {
            while next_edge < range_end {
                let edge = next_edge;
                next_edge += 1;
                let dest = slot.work.adjacent[edge];
                slot.work.nodes[dest].residual += share;
                if slot.work.nodes[dest].queued {
                    continue;
                }
                let mass = slot.work.nodes[dest].residual;
                match &slot.work.nodes[dest].degree {
                    Degree::Complete(r) => {
                        if !r.is_empty() && mass >= threshold(r.len()) {
                            slot.work.nodes[dest].queued = true;
                            slot.work.queue.push_back(dest);
                        }
                        continue;
                    }
                    Degree::AtLeast(lower) if mass < threshold((*lower).max(1)) => {
                        continue;
                    }
                    _ => {}
                }
                match self.prepare_probe(
                    &mut slot.work,
                    &mut slot.decoded,
                    &mut slot.dest_clock_reads,
                    walk,
                    anchor,
                    cutoff,
                    dest,
                    scratch,
                )? {
                    PreparedProbe::Immediate(eligible) => {
                        if eligible {
                            slot.work.nodes[dest].queued = true;
                            slot.work.queue.push_back(dest);
                        }
                    }
                    PreparedProbe::Deferred {
                        shard_idx,
                        offset,
                        len,
                    } => {
                        slot.phase = SlotPhase::NeedProbe {
                            job_local_idx,
                            start,
                            walk,
                            anchor,
                            cand_idx: dest,
                            cand_shard_idx: shard_idx,
                            cand_offset: offset,
                            cand_len: len,
                            resume: ProbeResume::Relax {
                                next_edge,
                                range_end,
                                share,
                            },
                        };
                        return Ok(());
                    }
                }
            }

            let Some(i) = slot.work.queue.pop_front() else {
                results[job_local_idx] = collect_walk_hits(
                    start,
                    walk,
                    &mut slot.work,
                    slot.pushes,
                    slot.decoded,
                    slot.dest_clock_reads,
                );
                slot.phase = SlotPhase::Idle;
                return Ok(());
            };
            slot.pushes += 1;
            let state = &mut slot.work.nodes[i];
            state.queued = false;
            let mass = std::mem::take(&mut state.residual);
            state.score += walk.restart * mass;
            let Degree::Complete(range) = &state.degree else {
                unreachable!()
            };
            share = (1.0 - walk.restart) * mass / range.len() as f64;
            next_edge = range.start;
            range_end = range.end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_walk_wave_chunk<'a>(
        &self,
        chunk: &[(usize, &'a NodeRecord, &'a CompiledWalk)],
        chunk_seed_visible: Option<&[bool]>,
        anchors: &[Option<&[i64]>],
        cutoff: Option<&NodeCutoff<'_>>,
        wave_width: usize,
        direct: bool,
        worker: &mut WaveWorkerScratch,
    ) -> Result<Vec<WalkResult>> {
        let mut results: Vec<WalkResult> = (0..chunk.len()).map(|_| WalkResult::default()).collect();
        if chunk.is_empty() {
            return Ok(results);
        }
        let active_slots = wave_width.min(chunk.len());
        let mut slots: Vec<WaveRootSlot<'a>> = worker
            .workspaces
            .drain(..active_slots)
            .map(|work| WaveRootSlot {
                work,
                pushes: 0,
                decoded: 0,
                dest_clock_reads: 0,
                phase: SlotPhase::Idle,
            })
            .collect();

        let run_res = (|| -> Result<()> {
            let mut next_job = 0usize;
            loop {
                for slot in &mut slots {
                    while matches!(slot.phase, SlotPhase::Idle) && next_job < chunk.len() {
                        let job_local_idx = next_job;
                        next_job += 1;
                        let (table, origin, walk) = chunk[job_local_idx];
                        let start = (table, origin.global_id);
                        let anchor = Self::walk_job_anchor(anchors, origin);
                        if walk.has_edge_clock && anchor.is_none() {
                            return Err(EngineError::InvalidRequest(
                                "clocked walk needs a seed timestamp".into(),
                            ));
                        }
                        let visible = match chunk_seed_visible {
                            Some(vis) => vis[job_local_idx],
                            None => self.walk_visible(
                                start,
                                walk,
                                anchor,
                                &mut worker.decode_scratch,
                                None,
                            )?,
                        };
                        if !visible {
                            results[job_local_idx] = WalkResult::default();
                            continue;
                        }
                        slot.work.reset();
                        slot.pushes = 0;
                        slot.decoded = 0;
                        slot.dest_clock_reads = 0;
                        let root = slot.work.position(start);
                        slot.work.nodes[root].residual = 1.0;

                        match self.prepare_probe(
                            &mut slot.work,
                            &mut slot.decoded,
                            &mut slot.dest_clock_reads,
                            walk,
                            anchor,
                            cutoff,
                            root,
                            &mut worker.decode_scratch,
                        )? {
                            PreparedProbe::Immediate(eligible) => {
                                if !eligible {
                                    slot.work.nodes.clear();
                                    results[job_local_idx] = WalkResult {
                                        hits: Vec::new(),
                                        pushes: 0,
                                        decoded: slot.decoded,
                                        dest_clock_reads: slot.dest_clock_reads,
                                    };
                                    continue;
                                }
                                slot.work.queue.push_back(root);
                                self.relax_and_advance_in_ram(
                                    slot,
                                    job_local_idx,
                                    start,
                                    walk,
                                    anchor,
                                    cutoff,
                                    0,
                                    0,
                                    0.0,
                                    &mut worker.decode_scratch,
                                    &mut results,
                                )?;
                            }
                            PreparedProbe::Deferred {
                                shard_idx,
                                offset,
                                len,
                            } => {
                                slot.phase = SlotPhase::NeedProbe {
                                    job_local_idx,
                                    start,
                                    walk,
                                    anchor,
                                    cand_idx: root,
                                    cand_shard_idx: shard_idx,
                                    cand_offset: offset,
                                    cand_len: len,
                                    resume: ProbeResume::InitRoot,
                                };
                            }
                        }
                    }
                }

                worker.wave_reqs.clear();
                let mut any_two_step = false;
                for (slot_idx, slot) in slots.iter().enumerate() {
                    if let SlotPhase::NeedProbe {
                        walk,
                        cand_idx,
                        cand_shard_idx,
                        cand_offset,
                        cand_len,
                        ..
                    } = slot.phase
                    {
                        let cand_table = slot.work.nodes[cand_idx].node.0;
                        if walk
                            .paths
                            .get(&cand_table)
                            .is_some_and(|ps| ps.iter().any(|p| p.len() > 1))
                        {
                            any_two_step = true;
                        }
                        let reader = &self.readers[cand_table][cand_shard_idx].reader;
                        let fd = reader.edges_raw_fd().ok_or_else(|| {
                            EngineError::Internal("missing edges_fd for walk io_uring".into())
                        })?;
                        worker.wave_reqs.push(ReadReq {
                            fd,
                            offset: cand_offset,
                            len: cand_len,
                            user_idx: slot_idx,
                        });
                    }
                }

                if worker.wave_reqs.is_empty() {
                    break;
                }

                worker.wave_reqs.sort_unstable_by_key(|r| (r.fd, r.offset));

                if !any_two_step {
                    let slices = worker
                        .uring
                        .read_batch(&worker.wave_reqs, direct)
                        .map_err(EngineError::Io)?;
                    for (slot_idx, slot) in slots.iter_mut().enumerate() {
                        let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
                        let SlotPhase::NeedProbe {
                            job_local_idx,
                            start,
                            walk,
                            anchor,
                            cand_idx,
                            cand_shard_idx,
                            resume,
                            ..
                        } = phase
                        else {
                            continue;
                        };
                        let raw = slices.get(slot_idx);
                        let eligible = self.finish_probe_from_raw(
                            &mut slot.work,
                            &mut slot.decoded,
                            &mut slot.dest_clock_reads,
                            walk,
                            anchor,
                            cutoff,
                            cand_idx,
                            cand_shard_idx,
                            raw,
                            &mut worker.decode_scratch,
                            None,
                        )?;
                        match resume {
                            ProbeResume::InitRoot => {
                                if !eligible {
                                    slot.work.nodes.clear();
                                    results[job_local_idx] = WalkResult {
                                        hits: Vec::new(),
                                        pushes: 0,
                                        decoded: slot.decoded,
                                        dest_clock_reads: slot.dest_clock_reads,
                                    };
                                } else {
                                    slot.work.queue.push_back(cand_idx);
                                    self.relax_and_advance_in_ram(
                                        slot,
                                        job_local_idx,
                                        start,
                                        walk,
                                        anchor,
                                        cutoff,
                                        0,
                                        0,
                                        0.0,
                                        &mut worker.decode_scratch,
                                        &mut results,
                                    )?;
                                }
                            }
                            ProbeResume::Relax {
                                next_edge,
                                range_end,
                                share,
                            } => {
                                if eligible {
                                    slot.work.nodes[cand_idx].queued = true;
                                    slot.work.queue.push_back(cand_idx);
                                }
                                self.relax_and_advance_in_ram(
                                    slot,
                                    job_local_idx,
                                    start,
                                    walk,
                                    anchor,
                                    cutoff,
                                    next_edge,
                                    range_end,
                                    share,
                                    &mut worker.decode_scratch,
                                    &mut results,
                                )?;
                            }
                        }
                    }
                } else {
                    worker.wave_copy_buf.clear();
                    worker.wave_copy_spans.clear();
                    worker.wave_copy_spans.resize(slots.len(), (0, 0));
                    {
                        let slices = worker
                            .uring
                            .read_batch(&worker.wave_reqs, direct)
                            .map_err(EngineError::Io)?;
                        for (slot_idx, slot) in slots.iter().enumerate() {
                            if matches!(slot.phase, SlotPhase::NeedProbe { .. }) {
                                let s = slices.get(slot_idx);
                                let off = worker.wave_copy_buf.len();
                                worker.wave_copy_buf.extend_from_slice(s);
                                worker.wave_copy_spans[slot_idx] = (off, s.len());
                            }
                        }
                    }

                    for (slot_idx, slot) in slots.iter_mut().enumerate() {
                        let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
                        let SlotPhase::NeedProbe {
                            job_local_idx,
                            start,
                            walk,
                            anchor,
                            cand_idx,
                            cand_shard_idx,
                            resume,
                            ..
                        } = phase
                        else {
                            continue;
                        };
                        let (off, len) = worker.wave_copy_spans[slot_idx];
                        let raw = &worker.wave_copy_buf[off..off + len];
                        let eligible = self.finish_probe_from_raw(
                            &mut slot.work,
                            &mut slot.decoded,
                            &mut slot.dest_clock_reads,
                            walk,
                            anchor,
                            cutoff,
                            cand_idx,
                            cand_shard_idx,
                            raw,
                            &mut worker.decode_scratch,
                            Some(TwoStepUringCtx {
                                uring: &mut worker.uring,
                                direct,
                                hop1_reqs: &mut worker.hop1_reqs,
                                hop1_copy_buf: &mut worker.hop1_copy_buf,
                                hop1_copy_spans: &mut worker.hop1_copy_spans,
                            }),
                        )?;
                        match resume {
                            ProbeResume::InitRoot => {
                                if !eligible {
                                    slot.work.nodes.clear();
                                    results[job_local_idx] = WalkResult {
                                        hits: Vec::new(),
                                        pushes: 0,
                                        decoded: slot.decoded,
                                        dest_clock_reads: slot.dest_clock_reads,
                                    };
                                } else {
                                    slot.work.queue.push_back(cand_idx);
                                    self.relax_and_advance_in_ram(
                                        slot,
                                        job_local_idx,
                                        start,
                                        walk,
                                        anchor,
                                        cutoff,
                                        0,
                                        0,
                                        0.0,
                                        &mut worker.decode_scratch,
                                        &mut results,
                                    )?;
                                }
                            }
                            ProbeResume::Relax {
                                next_edge,
                                range_end,
                                share,
                            } => {
                                if eligible {
                                    slot.work.nodes[cand_idx].queued = true;
                                    slot.work.queue.push_back(cand_idx);
                                }
                                self.relax_and_advance_in_ram(
                                    slot,
                                    job_local_idx,
                                    start,
                                    walk,
                                    anchor,
                                    cutoff,
                                    next_edge,
                                    range_end,
                                    share,
                                    &mut worker.decode_scratch,
                                    &mut results,
                                )?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })();

        // Always return borrowed PushWorkspaces back to worker scratch in reverse/original order.
        let mut returned: Vec<PushWorkspace> = slots.into_iter().map(|s| s.work).collect();
        returned.append(&mut worker.workspaces);
        worker.workspaces = returned;

        run_res?;
        Ok(results)
    }

    #[inline]
    fn walk_job_anchor(anchors: &[Option<&[i64]>], origin: &NodeRecord) -> Option<i64> {
        anchors
            .get(origin.seed_type_id as usize)
            .copied()
            .flatten()
            .and_then(|a| a.get(origin.seed_index as usize))
            .copied()
    }

    fn any_feature_uring_enabled(&self) -> bool {
        self.readers.iter().any(|shards| {
            shards.iter().any(|s| {
                s.reader.has_separate_features()
                    && s.reader.feature_io_mode() != IoMode::Mmap
                    && s.reader.features_raw_fd().is_some()
            })
        })
    }

    /// Precompute `walk_visible(start)` for all walk jobs in a single batched
    /// `io_uring` wave when any shard reads `features.bin` via `io_uring` or
    /// `O_DIRECT`, avoiding per-seed `QD=1` feature reads.
    fn precompute_seed_visibility(
        &self,
        jobs: &[(usize, &NodeRecord, &CompiledWalk)],
        anchors: &[Option<&[i64]>],
    ) -> Result<Option<Vec<bool>>> {
        if !self.any_feature_uring_enabled() {
            return Ok(None);
        }

        struct PendingSeedClock<'a> {
            job_idx: usize,
            table: usize,
            shard_idx: usize,
            local_id: u64,
            column: usize,
            anchor: i64,
            walk: &'a CompiledWalk,
            fd: diskgraph_index::io_uring_io::RawIoFd,
            offset: u64,
            len: usize,
        }

        let mut seed_visible = vec![true; jobs.len()];
        let mut pending: Vec<PendingSeedClock<'_>> = Vec::new();
        let mut scratch = RowPackDecodeScratch::default();
        let mut qd = 0usize;
        let mut direct = false;

        for (job_idx, &(table, origin, walk)) in jobs.iter().enumerate() {
            let anchor = Self::walk_job_anchor(anchors, origin);
            if walk.has_edge_clock && anchor.is_none() {
                return Err(EngineError::InvalidRequest(
                    "clocked walk needs a seed timestamp".into(),
                ));
            }
            let Some(&column) = walk.clocks.get(&table) else {
                continue;
            };
            let anchor = anchor.ok_or_else(|| {
                EngineError::InvalidRequest("clocked walk needs a seed timestamp".into())
            })?;
            let start = (table, origin.global_id);
            let (shard_idx, reader, local_id) = self.walk_shard(start)?;
            let cache_slot = walk
                .clock_caches
                .get(&table)
                .and_then(|shards| shards.get(shard_idx))
                .and_then(|slots| slots.get(local_id as usize));
            if let Some(slot) = cache_slot {
                let cached = slot.load(Relaxed);
                if cached != WALK_CLOCK_UNSET {
                    seed_visible[job_idx] = cached != WALK_CLOCK_NULL && cached <= anchor;
                    continue;
                }
            }
            if reader.has_separate_features()
                && reader.feature_io_mode() != IoMode::Mmap
                && reader.features_raw_fd().is_some()
            {
                let (offset, len) = reader
                    .feature_span(local_id)
                    .map_err(|e| EngineError::DataCorruption(e.to_string()))?
                    .ok_or_else(|| {
                        EngineError::DataCorruption("walk row clock is unavailable".into())
                    })?;
                let fd = reader.features_raw_fd().unwrap();
                qd = qd.max(reader.io_uring_qd());
                direct |= reader.is_features_direct_io();
                pending.push(PendingSeedClock {
                    job_idx,
                    table,
                    shard_idx,
                    local_id,
                    column,
                    anchor,
                    walk,
                    fd,
                    offset,
                    len,
                });
            } else {
                let row = reader
                    .features_for_node(local_id)
                    .map_err(|e| EngineError::DataCorruption(e.to_string()))?
                    .ok_or_else(|| {
                        EngineError::DataCorruption("walk row clock is unavailable".into())
                    })?;
                let decoded_time = self.decode_walk_clock_row(table, column, row, &mut scratch)?;
                seed_visible[job_idx] = match decoded_time {
                    None => {
                        if let Some(slot) = cache_slot {
                            slot.store(WALK_CLOCK_NULL, Relaxed);
                        }
                        false
                    }
                    Some(time) => {
                        if let Some(slot) = cache_slot {
                            if time != WALK_CLOCK_UNSET && time != WALK_CLOCK_NULL {
                                slot.store(time, Relaxed);
                            }
                        }
                        time <= anchor
                    }
                };
            }
        }

        if pending.is_empty() {
            return Ok(Some(seed_visible));
        }

        // Sort by (table, shard_idx, offset) so reads per features.bin fd are
        // contiguous and offset-ordered for NVMe locality and page coalescing.
        if !pending.windows(2).all(|w| {
            (w[0].table, w[0].shard_idx, w[0].offset) <= (w[1].table, w[1].shard_idx, w[1].offset)
        }) {
            pending.sort_unstable_by_key(|p| (p.table, p.shard_idx, p.offset));
        }

        const SEED_CLOCK_BATCH_CAP: usize = 4096;
        let mut reqs: Vec<ReadReq> = Vec::with_capacity(pending.len().min(SEED_CLOCK_BATCH_CAP));
        with_thread_uring_reader(qd, |uring| {
            for window in pending.chunks(SEED_CLOCK_BATCH_CAP) {
                reqs.clear();
                for (local_idx, item) in window.iter().enumerate() {
                    reqs.push(ReadReq {
                        fd: item.fd,
                        offset: item.offset,
                        len: item.len,
                        user_idx: local_idx,
                    });
                }
                let slices = uring.read_batch(&reqs, direct).map_err(EngineError::Io)?;
                for (local_idx, item) in window.iter().enumerate() {
                    let row = slices.get(local_idx);
                    let decoded_time = self.decode_walk_clock_row(
                        item.table,
                        item.column,
                        row,
                        &mut scratch,
                    )?;
                    let cache_slot = item
                        .walk
                        .clock_caches
                        .get(&item.table)
                        .and_then(|shards| shards.get(item.shard_idx))
                        .and_then(|slots| slots.get(item.local_id as usize));
                    seed_visible[item.job_idx] = match decoded_time {
                        None => {
                            if let Some(slot) = cache_slot {
                                slot.store(WALK_CLOCK_NULL, Relaxed);
                            }
                            false
                        }
                        Some(time) => {
                            if let Some(slot) = cache_slot {
                                if time != WALK_CLOCK_UNSET && time != WALK_CLOCK_NULL {
                                    slot.store(time, Relaxed);
                                }
                            }
                            time <= item.anchor
                        }
                    };
                }
            }
            Ok(())
        })
        .map_err(|e| match e.downcast::<EngineError>() {
            Ok(engine_err) => engine_err,
            Err(other) => EngineError::Internal(other.to_string()),
        })?;

        Ok(Some(seed_visible))
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_hits(
        &self,
        start: Node,
        walk: &CompiledWalk,
        anchor: Option<i64>,
        seed_visible: Option<bool>,
        cutoff: Option<&NodeCutoff<'_>>,
        work: &mut PushWorkspace,
        scratch: &mut RowPackDecodeScratch,
    ) -> Result<WalkResult> {
        if walk.has_edge_clock && anchor.is_none() {
            return Err(EngineError::InvalidRequest(
                "clocked walk needs a seed timestamp".into(),
            ));
        }
        let visible = match seed_visible {
            Some(v) => v,
            None => self.walk_visible(start, walk, anchor, scratch, None)?,
        };
        if !visible {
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
        Ok(collect_walk_hits(
            start,
            walk,
            work,
            pushes,
            decoded,
            dest_clock_reads,
        ))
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
        if jobs.is_empty() {
            return Ok(());
        }

        let seed_visible = self.precompute_seed_visibility(&jobs, anchors)?;

        let batches = if let Some((qd, direct)) = self.walk_uring_config() {
            let target_wave = qd.clamp(32, 64);
            let num_threads = self.thread_pool.current_num_threads().max(1);
            let per_thread = jobs.len().div_ceil(num_threads);
            let wave_width = target_wave.min(per_thread.max(8));
            let chunk_size = jobs.len().div_ceil(num_threads * 2).max(wave_width);
            let seed_vis_slice = seed_visible.as_deref();
            let chunk_batches = self.thread_pool.install(|| {
                jobs.par_chunks(chunk_size)
                    .enumerate()
                    .map_init(
                        || WaveWorkerScratch::new(qd, wave_width),
                        |worker, (chunk_idx, chunk)| {
                            let chunk_start = chunk_idx * chunk_size;
                            let chunk_vis =
                                seed_vis_slice.map(|v| &v[chunk_start..chunk_start + chunk.len()]);
                            self.run_walk_wave_chunk(
                                chunk,
                                chunk_vis,
                                anchors,
                                cutoff,
                                wave_width,
                                direct,
                                worker,
                            )
                        },
                    )
                    .collect::<Result<Vec<Vec<WalkResult>>>>()
            })?;
            let mut flat = Vec::with_capacity(jobs.len());
            for mut part in chunk_batches {
                flat.append(&mut part);
            }
            flat
        } else {
            let seed_vis_slice = seed_visible.as_deref();
            self.thread_pool.install(|| {
                jobs.par_iter()
                    .enumerate()
                    .map_init(
                        || (PushWorkspace::new(), RowPackDecodeScratch::default()),
                        |(work, scratch), (job_idx, (table, origin, walk))| {
                            let at = Self::walk_job_anchor(anchors, origin);
                            let precomputed_vis = seed_vis_slice.map(|v| v[job_idx]);
                            self.walk_hits(
                                (*table, origin.global_id),
                                walk,
                                at,
                                precomputed_vis,
                                cutoff,
                                work,
                                scratch,
                            )
                        },
                    )
                    .collect::<Result<Vec<_>>>()
            })?
        };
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
