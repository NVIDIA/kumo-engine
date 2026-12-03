// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Weighted sampling without replacement from a timestamp-visible suffix of packed edges.
use crate::edge_unpacker::EdgeUnpacker;
use crate::errors::{EngineError, Result};
use diskgraph_core::sortkey::SortKeyDecoder;
use diskgraph_index::weighted::WeightedRow;
use rand::distributions::{Distribution, Uniform};
use rand::{Rng, SeedableRng};
use smallvec::SmallVec;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

type Picks = SmallVec<[(u32, u64); 32]>;

/// A time decay applied to each edge's weight by its age in clock ticks.
#[derive(Debug, Clone, Copy)]
pub(super) enum Decay {
    /// `exp(-rate * age)`.
    Exponential { rate: f64 },
    /// `max(0, 1 - age / span)`.
    Linear { span: f64 },
}

impl Decay {
    fn factor(self, age: f64) -> f64 {
        match self {
            Self::Exponential { rate } => (-rate * age).exp(),
            Self::Linear { span } => (1.0 - age / span).max(0.0),
        }
    }
}

/// Draw up to `k` visible entries in proportion to their weights, without replacement.
///
/// `edges` is the timestamp-visible suffix of the row. `mask`, when present, hides further
/// destinations (for example facts after the batch's pseudo time). `decay` multiplies each
/// stored weight (1 when the relation stores none) by its decay at the edge's age before
/// the anchor, or before the newest visible edge when the root has no anchor. Exponential
/// ages always count from the newest visible edge: that only rescales every weight by the
/// same factor, and keeps long histories from underflowing to zero. Decay needs `row: None`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample(
    row: Option<WeightedRow<'_>>,
    mut edges: EdgeUnpacker<'_>,
    decoder: &SortKeyDecoder,
    k: usize,
    seed: Option<u64>,
    mask: Option<impl Fn(u64) -> bool>,
    decay: Option<(Decay, Option<i64>)>,
    mut emit: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    debug_assert!(decay.is_none() || row.is_none());
    let visible = edges.len();
    if visible == 0 || k == 0 || row.is_some_and(|r| r.total() == 0) {
        return Ok(());
    }
    let shown = |dst| mask.as_ref().is_none_or(|m| m(dst));
    let reference = decay.and_then(|(decay, anchor)| match (decay, anchor) {
        (Decay::Linear { .. }, Some(at)) => Some(at),
        _ => {
            let (mut dst, mut key) = ([0], [0]);
            (edges.clone().unpack_batch(&mut dst, &mut key) == 1)
                .then(|| decoder.decode(key[0]).0)
                .flatten()
        }
    });
    let weight = |dst, key| {
        if !shown(dst) {
            return None;
        }
        let stored = match (decoder.decode_weight(key), decay) {
            (Some(w), _) => w,
            (None, Some(_)) => 1.0,
            (None, None) => return None,
        };
        let w = match decay {
            None => stored,
            Some((decay, _)) => {
                let age = (reference? - decoder.decode(key).0?).max(0) as f64;
                stored * decay.factor(age)
            }
        };
        (w.is_finite() && w > 0.0).then_some(w)
    };
    if k >= visible {
        return scan(&mut edges, visible, |_, dst, key| {
            if weight(dst, key).is_some() {
                emit(dst)?;
            }
            Ok(())
        });
    }
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed.unwrap_or_else(rand::random));
    let mut picks = Picks::new();
    if let Some(row) = row {
        let first = row.count() as usize - visible;
        let tree = row.fenwick_bytes();
        // Without a timestamp cutoff the visible mass is the stored total; skip the tree reads.
        let visible_mass = if first == 0 {
            row.total()
        } else {
            tree_prefix(tree, visible)
        };
        if visible_mass == 0 {
            return Ok(());
        }
        let mut wanted = k;
        if k < visible.div_ceil(4) {
            let budget = k.saturating_mul(16).max(128);
            // A proposal lands in the timestamp-visible suffix with probability
            // visible_mass / total. Probe only when that should finish within half the
            // budget; a restrictive cutoff reads the visible tree prefix instead.
            if (k as u128) * u128::from(row.total()) * 2
                <= (budget as u128) * u128::from(visible_mass)
            {
                let mut occupied = 0u64;
                wanted = propose(row, k, budget, &mut rng, |pos, dst| {
                    if (pos as usize) < first || !shown(dst) {
                        return false;
                    }
                    let local = pos - first as u32;
                    let bit = 1u64 << (local % 64);
                    if occupied & bit != 0 && picks.iter().any(|&(i, _)| i == local) {
                        return false;
                    }
                    occupied |= bit;
                    picks.push((local, dst));
                    true
                });
                if wanted == 0 {
                    return emit_picks(&mut picks, emit);
                }
            }
        }
        let mut selected = vec![0u64; visible.div_ceil(64)];
        for &(local, _) in &picks {
            selected[local as usize / 64] |= 1 << (local % 64);
        }
        if picks.is_empty() && first == 0 && k == visible / 2 {
            wanted = propose(row, k, k.saturating_mul(8), &mut rng, |pos, dst| {
                if !shown(dst) {
                    return false;
                }
                let word = &mut selected[pos as usize / 64];
                let bit = 1 << (pos % 64);
                let fresh = *word & bit == 0;
                *word |= bit;
                fresh
            });
        }
        // Skewed rows and stalled proposals continue from the stored tree. Masked entries
        // are discovered on draw and removed, which keeps the draw conditional on visibility.
        let hidden = mask
            .as_ref()
            .map(|m| move |local: usize| !m(row.dst((first + local) as u32)));
        wanted = complete_from_tree(
            tree,
            &mut selected,
            visible,
            wanted,
            &mut rng,
            hidden,
            k.max(64),
        );
        if wanted == 0 {
            return emit_bits(edges, visible, &selected, emit);
        }
        // The mask hid too many draws. Continue exactly from the accepted entries.
        picks.clear();
        for (block, &word) in selected.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let local = block * 64 + bits.trailing_zeros() as usize;
                picks.push((local as u32, row.dst((first + local) as u32)));
                bits &= bits - 1;
            }
        }
    }
    complete_from_packed(edges, k, &mut picks, weight, &mut rng)?;
    emit_picks(&mut picks, emit)
}

// Independent probes in the small batch can overlap memory reads. Acceptance rejects each
// hidden or already drawn entry, preserving the relative mass of the remaining entries.
#[inline]
fn propose(
    row: WeightedRow<'_>,
    mut wanted: usize,
    mut budget: usize,
    rng: &mut impl Rng,
    mut accept: impl FnMut(u32, u64) -> bool,
) -> usize {
    let slots = Uniform::new(0, row.count());
    let coins = Uniform::new(0, row.total());
    while wanted > 0 && budget > 0 {
        let take = wanted.min(budget).min(8);
        let mut batch = [(0, 0); 8];
        for p in &mut batch[..take] {
            *p = row.probe(slots.sample(rng), coins.sample(rng));
        }
        for &(pos, dst) in &batch[..take] {
            wanted -= usize::from(accept(pos, dst));
        }
        budget -= take;
    }
    wanted
}

fn emit_picks(picks: &mut Picks, mut emit: impl FnMut(u64) -> Result<()>) -> Result<()> {
    picks.sort_unstable_by_key(|&(pos, _)| pos);
    picks.iter().try_for_each(|&(_, dst)| emit(dst))
}

fn emit_bits(
    mut edges: EdgeUnpacker<'_>,
    visible: usize,
    bits: &[u64],
    mut emit: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let (mut dst, mut key) = ([0; 64], [0; 64]);
    for (block, &word) in bits.iter().enumerate() {
        let count = (visible - block * 64).min(64);
        if word == 0 {
            edges.advance(count);
            continue;
        }
        edges.unpack_batch(&mut dst[..count], &mut key[..count]);
        let mut remaining = word;
        while remaining != 0 {
            emit(dst[remaining.trailing_zeros() as usize])?;
            remaining &= remaining - 1;
        }
    }
    Ok(())
}

fn tree_node(raw: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(raw[(i - 1) * 8..i * 8].try_into().unwrap())
}

/// Total stored mass of the first `n` leaves of a persisted (reversed) tree.
fn tree_prefix(raw: &[u8], mut n: usize) -> u64 {
    let mut sum = 0;
    while n != 0 {
        sum += tree_node(raw, n);
        n &= n - 1;
    }
    sum
}

struct Fenwick {
    nodes: Vec<u64>,
}

impl Fenwick {
    fn remove(&mut self, pos: usize, weight: u64) {
        let mut i = pos + 1;
        while i < self.nodes.len() {
            self.nodes[i] -= weight;
            i += i.isolate_lowest_one();
        }
    }

    // Return both the selected leaf and the ticket relative to its start.
    #[inline]
    fn locate(&self, mut ticket: u64) -> (usize, u64) {
        let mut pos = 0;
        let mut step = 1usize << (self.nodes.len() - 1).ilog2();
        while step > 0 {
            let next = pos + step;
            if next < self.nodes.len() && self.nodes[next] <= ticket {
                ticket -= self.nodes[next];
                pos = next;
            }
            step >>= 1;
        }
        (pos, ticket)
    }

    fn leaf(&self, pos: usize) -> u64 {
        let i = pos + 1;
        let mut value = self.nodes[i];
        let stop = i & (i - 1);
        let mut prev = pos;
        while prev != stop {
            value -= self.nodes[prev];
            prev &= prev - 1;
        }
        value
    }
}

/// Draw `wanted` more entries from the visible tree prefix, skipping `selected` ones.
/// `hidden` reports masked entries by visible position; each is removed when drawn, at
/// most `rejections` times. Returns how many draws remain when that limit is reached.
fn complete_from_tree(
    raw: &[u8],
    selected: &mut [u64],
    visible: usize,
    mut wanted: usize,
    rng: &mut impl Rng,
    hidden: Option<impl Fn(usize) -> bool>,
    mut rejections: usize,
) -> usize {
    // The persisted tree uses reverse edge order: a timestamp-visible suffix is a tree prefix.
    let mut nodes = Vec::with_capacity(visible + 1);
    nodes.push(0);
    nodes.extend(
        raw[..visible * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| u64::from_le_bytes(bytes)),
    );
    let mut tree = Fenwick { nodes };
    let mut remaining = tree_prefix(raw, visible);
    for (block, &word) in selected.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let pos = visible - 1 - (block * 64 + bits.trailing_zeros() as usize);
            let weight = tree.leaf(pos);
            tree.remove(pos, weight);
            remaining -= weight;
            bits &= bits - 1;
        }
    }
    while wanted > 0 && remaining > 0 {
        let ticket = rng.gen_range(0..remaining);
        let (pos, _) = tree.locate(remaining - 1 - ticket);
        let weight = tree.leaf(pos);
        tree.remove(pos, weight);
        remaining -= weight;
        let physical = visible - 1 - pos;
        if hidden.as_ref().is_some_and(|h| h(physical)) {
            if rejections == 0 {
                return wanted;
            }
            rejections -= 1;
            continue;
        }
        selected[physical / 64] |= 1 << (physical % 64);
        wanted -= 1;
    }
    0
}

struct Key {
    log: f64,
    pos: u32,
    dst: u64,
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.log
            .total_cmp(&other.log)
            .then(self.pos.cmp(&other.pos))
    }
}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Key {}

/// A uniform draw in (0, 1].
fn open_unit(rng: &mut impl Rng) -> f64 {
    1.0 - rng.gen::<f64>()
}

/// Weight to skip before the next reservoir replacement, given the smallest log key.
fn skip_mass(threshold: f64, rng: &mut impl Rng) -> f64 {
    if threshold < 0.0 {
        open_unit(rng).ln() / threshold
    } else {
        f64::INFINITY
    }
}

// Continue successive draws in one streaming pass with O(k) scratch, using the
// Efraimidis-Spirakis exponential-jump reservoir. Given the accepted `picks`, the remaining
// draws are proportional to weight among the unpicked eligible entries. Keys are kept as
// logarithms so Float16, Float32 and integer weights of any magnitude stay comparable.
fn complete_from_packed(
    edges: EdgeUnpacker<'_>,
    k: usize,
    picks: &mut Picks,
    weight: impl Fn(u64, u64) -> Option<f64>,
    rng: &mut impl Rng,
) -> Result<()> {
    let Some(wanted) = k.checked_sub(picks.len()).filter(|&n| n > 0) else {
        return Ok(());
    };
    let mut used: SmallVec<[u32; 32]> = picks.iter().map(|&(pos, _)| pos).collect();
    used.sort_unstable();
    let mut used = used.into_iter().peekable();
    let mut reservoir: BinaryHeap<Reverse<Key>> = BinaryHeap::with_capacity(wanted);
    let mut skip = 0.0;
    let visible = edges.len();
    scan(&mut edges.clone(), visible, |pos, dst, key| {
        let pos = pos as u32;
        if used.next_if_eq(&pos).is_some() {
            return Ok(());
        }
        let Some(w) = weight(dst, key) else {
            return Ok(());
        };
        if reservoir.len() < wanted {
            let log = open_unit(rng).ln() / w;
            reservoir.push(Reverse(Key { log, pos, dst }));
            if reservoir.len() == wanted {
                skip = skip_mass(reservoir.peek().unwrap().0.log, rng);
            }
            return Ok(());
        }
        skip -= w;
        if skip > 0.0 {
            return Ok(());
        }
        // The entrant's key is uniform above the current threshold raised to its weight.
        let mut top = reservoir.peek_mut().unwrap();
        let threshold = top.0.log;
        let log = (rng.gen::<f64>() * (threshold * w).exp_m1()).ln_1p() / w;
        *top = Reverse(Key { log, pos, dst });
        drop(top);
        skip = skip_mass(reservoir.peek().unwrap().0.log, rng);
        Ok(())
    })?;
    picks.extend(reservoir.into_iter().map(|Reverse(key)| (key.pos, key.dst)));
    Ok(())
}

fn scan(
    edges: &mut EdgeUnpacker<'_>,
    len: usize,
    mut visit: impl FnMut(usize, u64, u64) -> Result<()>,
) -> Result<()> {
    let (mut dst, mut key) = ([0; 128], [0; 128]);
    let mut offset = 0;
    while offset < len {
        let take = (len - offset).min(dst.len());
        let count = edges.unpack_batch(&mut dst[..take], &mut key[..take]);
        if count != take {
            return Err(EngineError::DataCorruption("truncated packed edges".into()));
        }
        for i in 0..count {
            visit(offset + i, dst[i], key[i])?;
        }
        offset += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskgraph_index::layout::RelationLayout;
    use rand_chacha::ChaCha8Rng;

    const NO_MASK: Option<fn(usize) -> bool> = None;

    fn tree_bytes(physical: &[u64]) -> Vec<u8> {
        let mut nodes: Vec<u64> = physical.iter().rev().copied().collect();
        for i in 1..=nodes.len() {
            let parent = i + i.isolate_lowest_one();
            if parent <= nodes.len() {
                nodes[parent - 1] += nodes[i - 1];
            }
        }
        nodes.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    #[test]
    fn tree_draws_skip_masked_entries_and_report_an_exhausted_budget() {
        // Physical order [1000, 9, 1]; the mask hides the heavy entry.
        let raw = tree_bytes(&[1000, 9, 1]);
        assert_eq!(tree_prefix(&raw, 3), 1010);
        let mut rng = ChaCha8Rng::seed_from_u64(29);
        let mut nine = 0;
        for _ in 0..4000 {
            let mut selected = [0];
            let left = complete_from_tree(
                &raw,
                &mut selected,
                3,
                1,
                &mut rng,
                Some(|p: usize| p == 0),
                1,
            );
            assert_eq!(left, 0);
            assert!(matches!(selected[0], 0b010 | 0b100));
            nine += usize::from(selected[0] == 0b010);
        }
        // P(9) = 0.9; four standard deviations is about 76 draws.
        assert!((3524..=3676).contains(&nine), "{nine}");
        // Without a rejection allowance the first masked draw hands back the request.
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut selected = [0];
        let left = complete_from_tree(
            &raw,
            &mut selected,
            3,
            2,
            &mut rng,
            Some(|p: usize| p == 0),
            0,
        );
        assert_eq!(selected[0] & 1, 0);
        assert!(left > 0 || selected[0] == 0b110);
    }

    #[test]
    fn streaming_draws_match_successive_sampling_without_replacement() {
        let layout = RelationLayout {
            relation_id: 0,
            dst_bits: 4,
            dst_mask: 15,
            dest_sort_key_bits: Some(4),
            dest_sort_key_mask: Some(15),
            entry_bytes: 1,
        };
        // Destinations 0..4 carry weights 1, 2, 3, 4 in their sort-key nibble.
        let data = [0x10, 0x21, 0x32, 0x43];
        let w = [1.0, 2.0, 3.0, 4.0];
        let total: f64 = w.iter().sum();
        // Exact inclusion probability for two successive proportional draws.
        let expected: Vec<f64> = (0..4)
            .map(|i| {
                w[i] / total
                    + (0..4)
                        .filter(|&j| j != i)
                        .map(|j| w[j] / total * w[i] / (total - w[j]))
                        .sum::<f64>()
            })
            .collect();
        let trials = 40_000;
        let mut counts = [0usize; 4];
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for _ in 0..trials {
            let mut picks = Picks::new();
            complete_from_packed(
                EdgeUnpacker::new(&data, &layout),
                2,
                &mut picks,
                |_, key| Some(key as f64),
                &mut rng,
            )
            .unwrap();
            assert_eq!(picks.len(), 2);
            assert_ne!(picks[0].0, picks[1].0);
            for &(pos, dst) in &picks {
                assert_eq!(pos as u64, dst);
                counts[pos as usize] += 1;
            }
        }
        for i in 0..4 {
            let p = expected[i];
            let sd = (trials as f64 * p * (1.0 - p)).sqrt();
            let diff = (counts[i] as f64 - trials as f64 * p).abs();
            assert!(
                diff < 4.5 * sd,
                "entry {i}: {} vs {}",
                counts[i],
                trials as f64 * p
            );
        }
    }

    #[test]
    fn integer_ticket_boundaries_at_u64_max() {
        let huge = u64::MAX - 3;
        let mut tree = Fenwick {
            nodes: vec![0, 0, huge, 2, u64::MAX],
        };
        assert_eq!(tree.locate(0), (1, 0));
        assert_eq!(tree.locate(huge - 1), (1, huge - 1));
        assert_eq!(tree.locate(huge), (2, 0));
        assert_eq!(tree.locate(u64::MAX - 1), (3, 0));
        tree.remove(1, huge);
        assert_eq!(tree.locate(2), (3, 0));
    }

    #[test]
    fn alias_handoff_excludes_hidden_and_already_drawn_mass() {
        // The visible suffix in physical order is [10000, 9, 1]. Alias already picked 10000.
        // The last serialized tree node also includes a future edge; a prefix read excludes it.
        let raw = [1u64, 10, 10000, 11010]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>();
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut heavy = 0;
        for _ in 0..2000 {
            let mut selected = [1];
            let left = complete_from_tree(&raw, &mut selected, 3, 1, &mut rng, NO_MASK, 0);
            assert_eq!(left, 0);
            assert!(matches!(selected[0], 0b011 | 0b101));
            heavy += usize::from(selected[0] == 0b011);
        }
        assert!((1730..=1870).contains(&heavy), "{heavy}");
    }

    #[test]
    fn packed_handoff_preserves_tiny_weights_and_parallel_edges() {
        let layout = RelationLayout {
            relation_id: 0,
            dst_bits: 4,
            dst_mask: 15,
            dest_sort_key_bits: Some(4),
            dest_sort_key_mask: Some(15),
            entry_bytes: 1,
        };
        let data = [0x02, 0x12, 0x24, 0x37, 0x47, 0x5e];
        let quantum = f64::from(f32::from_bits(1));
        let weights = [
            f64::from(f32::MAX),
            quantum * 9.0,
            quantum,
            0.,
            0.,
            f64::from(u32::MAX),
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(53);
        let mut heavy = 0;
        for _ in 0..2000 {
            let mut picks = Picks::from_slice(&[(0, 2)]);
            complete_from_packed(
                EdgeUnpacker::new(&data, &layout),
                2,
                &mut picks,
                |dst, key| {
                    let w = weights[key as usize];
                    (dst != 14 && w > 0.).then_some(w)
                },
                &mut rng,
            )
            .unwrap();
            assert!(matches!(picks[1], (1, 2) | (2, 4)));
            heavy += usize::from(picks[1] == (1, 2));
        }
        assert!((1730..=1870).contains(&heavy), "{heavy}");
    }
}
