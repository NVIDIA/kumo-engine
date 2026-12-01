// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact sampling without replacement from a timestamp-visible suffix of packed edges.
use crate::edge_unpacker::EdgeUnpacker;
use crate::errors::{EngineError, Result};
use diskgraph_core::sortkey::SortKeyDecoder;
use diskgraph_index::weighted::{weight_parts, WeightedRow};
use num_bigint::{BigUint, RandBigInt};
use rand::distributions::{Distribution, Uniform};
use rand::{Rng, SeedableRng};
use smallvec::SmallVec;
use std::collections::HashSet;
use std::ops::SubAssign;

type Picks = SmallVec<[(u32, u64); 32]>;

pub(super) fn sample(
    row: Option<WeightedRow<'_>>,
    mut edges: EdgeUnpacker<'_>,
    decoder: &SortKeyDecoder,
    k: usize,
    seed: Option<u64>,
    visible_dst: impl Fn(u64) -> bool,
    mut emit: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let visible = edges.len();
    if visible == 0 || k == 0 || row.is_some_and(|r| r.total() == 0) {
        return Ok(());
    }
    let weight = |dst, key| {
        if visible_dst(dst) {
            decoder
                .decode_weight(key)
                .filter(|w| w.is_finite() && *w > 0.0)
        } else {
            None
        }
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
        if k >= visible.div_ceil(4) {
            let mut selected = vec![0u64; visible.div_ceil(64)];
            let mut wanted = k;
            if first == 0 && k == visible / 2 {
                wanted = propose(row, k, k.saturating_mul(8), &mut rng, |pos, _| {
                    let word = &mut selected[pos as usize / 64];
                    let bit = 1 << (pos % 64);
                    let fresh = *word & bit == 0;
                    *word |= bit;
                    fresh
                });
            }
            if wanted > 0 {
                complete_from_tree(
                    row.fenwick_bytes(),
                    &mut selected,
                    visible,
                    wanted,
                    &mut rng,
                );
            }
            return emit_bits(edges, visible, &selected, emit);
        }
        let mut occupied = 0u64;
        let wanted = propose(
            row,
            k,
            k.saturating_mul(16).max(128),
            &mut rng,
            |pos, dst| {
                if (pos as usize) < first {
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
            },
        );
        if wanted == 0 {
            return emit_picks(&mut picks, emit);
        }
    }
    // Continue from accepted proposals when skew or a restrictive cutoff exhausts the budget.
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

struct Fenwick<T> {
    nodes: Vec<T>,
}

impl<T> Fenwick<T>
where
    T: PartialOrd,
    for<'a> T: SubAssign<&'a T>,
{
    fn remove(&mut self, pos: usize, weight: &T) {
        let mut i = pos + 1;
        while i < self.nodes.len() {
            self.nodes[i] -= weight;
            i += i.isolate_lowest_one();
        }
    }

    // Return both the selected leaf and the ticket relative to its start.
    #[inline]
    fn locate(&self, mut ticket: T) -> (usize, T) {
        let mut pos = 0;
        let mut step = 1usize << (self.nodes.len() - 1).ilog2();
        while step > 0 {
            let next = pos + step;
            if next < self.nodes.len() && self.nodes[next] <= ticket {
                ticket -= &self.nodes[next];
                pos = next;
            }
            step >>= 1;
        }
        (pos, ticket)
    }
}

impl Fenwick<u64> {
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

fn complete_from_tree(
    raw: &[u8],
    selected: &mut [u64],
    visible: usize,
    wanted: usize,
    rng: &mut impl Rng,
) {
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
    let mut remaining = 0;
    let mut i = visible;
    while i != 0 {
        remaining += tree.nodes[i];
        i &= i - 1;
    }
    for (block, &word) in selected.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let pos = visible - 1 - (block * 64 + bits.trailing_zeros() as usize);
            let weight = tree.leaf(pos);
            tree.remove(pos, &weight);
            remaining -= weight;
            bits &= bits - 1;
        }
    }
    for _ in 0..wanted {
        if remaining == 0 {
            break;
        }
        let ticket = rng.gen_range(0..remaining);
        let (pos, _) = tree.locate(remaining - 1 - ticket);
        let weight = tree.leaf(pos);
        tree.remove(pos, &weight);
        remaining -= weight;
        let physical = visible - 1 - pos;
        selected[physical / 64] |= 1 << (physical % 64);
    }
}

// Every positive stored weight (Float16/32 or an unsigned integer) is a multiple of 2^-149.
// Wide integers keep even the smallest positive Float32 selectable next to the largest.
fn exact_mass(weight: f64) -> BigUint {
    let (mantissa, exp) = weight_parts(weight);
    BigUint::from(mantissa) << (exp + 149) as usize
}

// Build at most k block totals. One ticket chooses a block and its residual selects
// the entry. This takes one initial scan and at most k scans of ceil(visible/k) edges,
// with O(k) scratch even for a high-degree row with arbitrary destination visibility.
fn complete_from_packed(
    edges: EdgeUnpacker<'_>,
    k: usize,
    picks: &mut Picks,
    weight: impl Fn(u64, u64) -> Option<f64>,
    rng: &mut impl Rng,
) -> Result<()> {
    let visible = edges.len();
    let width = visible.div_ceil(k);
    let mut nodes = vec![BigUint::default(); visible.div_ceil(width) + 1];
    let mut used: HashSet<u32> = picks.iter().map(|&(pos, _)| pos).collect();
    scan(&mut edges.clone(), visible, |pos, dst, key| {
        if !used.contains(&(pos as u32)) {
            if let Some(w) = weight(dst, key) {
                nodes[pos / width + 1] += exact_mass(w);
            }
        }
        Ok(())
    })?;
    let mut remaining: BigUint = nodes.iter().sum();
    for i in 1..nodes.len() {
        let parent = i + i.isolate_lowest_one();
        if parent < nodes.len() {
            let (left, right) = nodes.split_at_mut(parent);
            right[0] += &left[i];
        }
    }
    let mut tree = Fenwick { nodes };
    let zero = BigUint::default();
    while picks.len() < k && remaining > zero {
        let (block, mut ticket) = tree.locate(rng.gen_biguint_below(&remaining));
        let start = block * width;
        let mut slice = edges.clone();
        slice.advance(start);
        let mut drawn = None;
        scan(
            &mut slice,
            width.min(visible - start),
            |offset, dst, key| {
                let pos = (start + offset) as u32;
                if drawn.is_none() && !used.contains(&pos) {
                    if let Some(w) = weight(dst, key) {
                        let mass = exact_mass(w);
                        if ticket < mass {
                            drawn = Some((pos, dst, mass));
                        } else {
                            ticket -= mass;
                        }
                    }
                }
                Ok(())
            },
        )?;
        let (pos, dst, mass) = drawn.ok_or_else(|| {
            EngineError::DataCorruption("weighted ticket outside packed edges".into())
        })?;
        used.insert(pos);
        picks.push((pos, dst));
        tree.remove(block, &mass);
        remaining -= mass;
    }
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
        tree.remove(1, &huge);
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
            complete_from_tree(&raw, &mut selected, 3, 1, &mut rng);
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
        assert_eq!(exact_mass(quantum), BigUint::from(1u32));
        assert_eq!(
            exact_mass(f64::from(u32::MAX)),
            BigUint::from(u32::MAX) << 149
        );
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
