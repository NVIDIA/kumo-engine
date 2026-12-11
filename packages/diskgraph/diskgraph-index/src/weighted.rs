// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional raw-weight indexes for first visits to high-degree relation segments.

use crate::builder::{EdgeRec, MemoryBudget};
use anyhow::{ensure, Result};
use diskgraph_core::{metadata::EdgeRelationMetadata, sortkey::SortKeyDecoder};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const WEIGHTED_FILENAME: &str = "weighted.bin";
pub(crate) const MIN_DEGREE: usize = 2048;
const MAGIC: &[u8; 8] = b"DGWGHT01";
// offsets.bin ends with this magic + a SHA-256 of the indexed input rows and their layout.
pub(crate) const TAG: usize = 40;
// Header: tag, packed edge file size, directory byte offset.
const HEADER: usize = TAG + 16;
// Directory record: edge offset, payload offset, total mass, newest timestamp, count, ID width.
const ENTRY: usize = 40;

fn u64_at(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}
fn u32_at(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

pub(crate) struct WeightedFile {
    map: Mmap,
    directory: usize,
}

impl WeightedFile {
    pub(crate) fn open(dir: &Path, offsets: &[u8], edges_len: usize) -> Result<Option<Self>> {
        let tag = &offsets[offsets.len().saturating_sub(TAG)..];
        if tag.len() != TAG || !tag.starts_with(MAGIC) {
            return Ok(None);
        }
        let file = match File::open(dir.join(WEIGHTED_FILENAME)) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let map = unsafe { Mmap::map(&file)? };
        ensure!(
            map.len() >= HEADER && &map[..TAG] == tag && u64_at(&map[TAG..]) == edges_len as u64,
            "weighted index does not match packed shard"
        );
        let directory = usize::try_from(u64_at(&map[TAG + 8..]))?;
        ensure!(
            (HEADER..=map.len()).contains(&directory) && (map.len() - directory) % ENTRY == 0,
            "invalid weighted directory"
        );
        crate::reader::advise_random(&map);
        Ok(Some(Self { map, directory }))
    }

    pub(crate) fn row(&self, edge_offset: usize, count: u32) -> Option<WeightedRow<'_>> {
        // Bisect the fixed-size directory records in place.
        let mut entry = &self.map[self.directory..];
        while entry.len() > ENTRY {
            let middle = (entry.len() / ENTRY / 2) * ENTRY;
            let (lower, upper) = entry.split_at(middle);
            entry = if (edge_offset as u64) < u64_at(upper) {
                lower
            } else {
                upper
            };
        }
        if entry.is_empty() || u64_at(entry) != edge_offset as u64 {
            return None;
        }
        let width = u32_at(&entry[36..]) as usize;
        if u32_at(&entry[32..]) != count || !matches!(width, 4 | 8) {
            return None;
        }
        let start = usize::try_from(u64_at(&entry[8..])).ok()?;
        let total = u64_at(&entry[16..]);
        let n = if total == 0 { 0 } else { count as usize };
        let alias_end = start.checked_add(n.checked_mul(12 + 2 * width)?)?;
        let end = alias_end.checked_add(n.checked_mul(8)?)?;
        if start < HEADER || end > self.directory {
            return None;
        }
        Some(WeightedRow {
            alias: &self.map[start..alias_end],
            tree: &self.map[alias_end..end],
            width,
            total,
            latest: u64_at(&entry[24..]) as i64,
            count,
        })
    }
}

#[derive(Copy, Clone)]
pub struct WeightedRow<'a> {
    alias: &'a [u8],
    tree: &'a [u8],
    width: usize,
    total: u64,
    latest: i64,
    count: u32,
}

impl<'a> WeightedRow<'a> {
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn total(&self) -> u64 {
        self.total
    }
    pub fn latest_timestamp(&self) -> i64 {
        self.latest
    }
    /// Reversed inclusive Fenwick nodes, little-endian u64s with no sentinel.
    pub fn fenwick_bytes(&self) -> &'a [u8] {
        self.tree
    }

    /// Destination stored for the entry at row position `pos`.
    #[inline]
    pub fn dst(&self, pos: u32) -> u64 {
        let at = &self.alias[pos as usize * (12 + 2 * self.width) + 12..];
        if self.width == 4 {
            u64::from(u32_at(at))
        } else {
            u64_at(at)
        }
    }

    /// Walker alias draw. Caller supplies a uniform slot and an integer coin in [0, total).
    #[inline]
    pub fn probe(&self, slot: u32, coin: u64) -> (u32, u64) {
        let record = &self.alias[slot as usize * (12 + 2 * self.width)..];
        let (pos, dst) = if coin < u64_at(record) {
            (slot, &record[12..])
        } else {
            (u32_at(&record[8..]), &record[12 + self.width..])
        };
        (
            pos,
            if self.width == 4 {
                u64::from(u32_at(dst))
            } else {
                u64_at(dst)
            },
        )
    }
}

pub(crate) struct WeightedWriter {
    path: PathBuf,
    decoders: Vec<Option<SortKeyDecoder>>,
    out: Option<BufWriter<File>>,
    rows: Vec<(u64, u64, u64, i64, u32, u32)>,
    position: u64,
    fingerprint: Sha256,
    budget: Option<Arc<MemoryBudget>>,
}

impl WeightedWriter {
    pub(crate) fn new(
        dir: &Path,
        relations: &[EdgeRelationMetadata],
        budget: Option<Arc<MemoryBudget>>,
    ) -> Result<Self> {
        // An interrupted/direct rebuild may reuse the directory, even when its new rows are small.
        match fs::remove_file(dir.join(WEIGHTED_FILENAME)) {
            Ok(()) => (),
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        let mut fingerprint = Sha256::new();
        let mut decoders = Vec::with_capacity(relations.len());
        for rel in relations {
            let key = rel
                .dest_sort_key
                .as_ref()
                .filter(|key| key.weight.as_ref().is_some_and(|w| w.sampling_index));
            if let Some(key) = key {
                fingerprint.update(serde_json::to_vec(key)?);
            }
            decoders.push(key.map(SortKeyDecoder::new));
        }
        Ok(Self {
            path: dir.join(WEIGHTED_FILENAME),
            decoders,
            out: None,
            rows: Vec::new(),
            position: HEADER as u64,
            fingerprint,
            budget,
        })
    }

    // 'edges' and 'packed' are the identical sorted, truncated segment passed to the edge writer.
    pub(crate) fn append(
        &mut self,
        layout: &crate::layout::RelationLayout,
        offset: u64,
        edges: &[EdgeRec],
        packed: &[u8],
    ) -> Result<()> {
        let Some(decoder) = &self.decoders[layout.relation_id as usize] else {
            return Ok(());
        };
        let key = |e: &EdgeRec| e.dest_sort_key.unwrap_or(0);
        let ordered_clock =
            decoder.timestamps_follow_packed_order(layout.dest_sort_key_bits.unwrap_or(64));
        let timestamp = |raw| decoder.decode(raw).0.unwrap_or(i64::MIN);
        let mut previous = edges.first().map(key).unwrap_or(0);
        let latest = timestamp(previous);
        let mut unit = i32::MAX;
        for e in edges {
            let raw = key(e);
            // Each input is sorted by descending packed key. Check custom clocks and
            // boundaries between multiple inputs for the same relation.
            if (!ordered_clock || raw > previous) && timestamp(raw) > timestamp(previous) {
                return Ok(());
            }
            previous = raw;
            unit = unit.min(weight_parts(decoder.decode_weight(raw).unwrap()).1);
        }
        // Never wait while retaining the shard's edge buffers. An undersized budget
        // can omit an accelerator without changing which edges are eligible.
        let scratch = if unit == i32::MAX {
            0
        } else {
            edges.len() as u64 * 48
        };
        let _reservation = if let Some(budget) = &self.budget {
            let Some(guard) = budget.try_acquire(scratch) else {
                return Ok(());
            };
            Some(guard)
        } else {
            None
        };
        let mut mass = Vec::new();
        let mut total = 0u64;
        if unit != i32::MAX {
            mass.reserve_exact(edges.len());
            for e in edges {
                let (mantissa, exp) = weight_parts(decoder.decode_weight(key(e)).unwrap());
                let m = if mantissa == 0 {
                    0
                } else {
                    let shift = (exp - unit) as u32;
                    if shift >= 64 || mantissa > (u64::MAX >> shift) {
                        return Ok(());
                    }
                    mantissa << shift
                };
                let Some(next) = total.checked_add(m) else {
                    return Ok(());
                };
                total = next;
                mass.push(m);
            }
        }
        let width = if edges.iter().all(|edge| edge.dst <= u64::from(u32::MAX)) {
            4
        } else {
            8
        };
        if self.out.is_none() {
            let mut out = BufWriter::new(File::create(&self.path)?);
            out.write_all(&[0; HEADER])?;
            self.out = Some(out);
        }
        self.rows.push((
            offset,
            self.position,
            total,
            latest,
            edges.len() as u32,
            width as u32,
        ));
        self.fingerprint.update(offset.to_le_bytes());
        self.fingerprint.update(layout.relation_id.to_le_bytes());
        self.fingerprint.update([layout.dst_bits]);
        self.fingerprint.update(packed);
        if total == 0 {
            return Ok(());
        }
        let out = self.out.as_mut().unwrap();
        write_alias(out, &mass, total, edges, width)?;
        // A cutoff hides a leading prefix in packed order. Reversing the tree makes the
        // visible edges a Fenwick prefix of any length with no per-query rebuild.
        mass.reverse();
        for i in 1..=mass.len() {
            let parent = i + (i & i.wrapping_neg());
            if parent <= mass.len() {
                mass[parent - 1] += mass[i - 1];
            }
        }
        for m in mass {
            out.write_all(&m.to_le_bytes())?;
        }
        self.position += (edges.len() * (20 + 2 * width)) as u64;
        Ok(())
    }

    pub(crate) fn finish(self, edge_bytes: u64) -> Result<Option<[u8; TAG]>> {
        let Some(mut out) = self.out else {
            return Ok(None);
        };
        for row in self.rows {
            bincode::serialize_into(&mut out, &row)?;
        }
        let mut tag = [0u8; TAG];
        tag[..8].copy_from_slice(MAGIC);
        tag[8..].copy_from_slice(&self.fingerprint.finalize());
        out.seek(SeekFrom::Start(0))?;
        out.write_all(&tag)?;
        out.write_all(&edge_bytes.to_le_bytes())?;
        out.write_all(&self.position.to_le_bytes())?;
        out.flush()?;
        Ok(Some(tag))
    }
}

/// Split a decoded positive packed weight into an odd mantissa and binary exponent.
/// Packed floats and integers are normal in f64. Ineligible entries have zero mantissa.
pub fn weight_parts(w: f64) -> (u64, i32) {
    if !w.is_finite() || w <= 0. {
        return (0, i32::MAX);
    }
    let bits = w.to_bits();
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let zeros = mantissa.trailing_zeros();
    (mantissa >> zeros, (bits >> 52) as i32 - 1075 + zeros as i32)
}

fn write_alias(
    out: &mut impl Write,
    mass: &[u64],
    total: u64,
    edges: &[EdgeRec],
    width: usize,
) -> Result<()> {
    // n slots each receive exactly 'total' integer units. The u128 product fits even for u32::MAX slots.
    let mut scaled: Vec<_> = mass
        .iter()
        .map(|&m| u128::from(m) * mass.len() as u128)
        .collect();
    let mut alias: Vec<u32> = (0..mass.len() as u32).collect();
    let (mut small, mut large): (Vec<_>, Vec<_>) = alias
        .iter()
        .copied()
        .partition(|&i| scaled[i as usize] < u128::from(total));
    while !small.is_empty() && !large.is_empty() {
        let s = small.pop().unwrap() as usize;
        let l = large.pop().unwrap();
        alias[s] = l;
        let remaining = scaled[l as usize] - (u128::from(total) - scaled[s]);
        scaled[l as usize] = remaining;
        if remaining < u128::from(total) {
            small.push(l);
        } else {
            large.push(l);
        }
    }
    for (i, alternate) in alias.into_iter().enumerate() {
        out.write_all(&(scaled[i] as u64).to_le_bytes())?;
        out.write_all(&alternate.to_le_bytes())?;
        out.write_all(&edges[i].dst.to_le_bytes()[..width])?;
        out.write_all(&edges[alternate as usize].dst.to_le_bytes()[..width])?;
    }
    Ok(())
}
