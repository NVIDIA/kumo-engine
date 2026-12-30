// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io_uring_io::{IoConfig, IoFile, IoMode, RawIoFd};
use crate::layout::{
    EdgeListView, OffsetFileHeader, RelationLayout, RelationSegment, DELTA_CHUNK, EDGES_FILENAME,
    FEATURES_FILENAME, FEATURE_OFFSETS_FILENAME, LAYOUT_VERSION, OFFSETS_FILENAME,
    SPLIT_LAYOUT_VERSION,
};
use anyhow::{Context, Result};
use diskgraph_core::errors::DiskgraphError;
#[cfg(unix)]
use libc::madvise;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

struct SplitFeatures {
    offsets: Mmap,
    data: Mmap,
}

#[derive(Clone, Copy)]
enum SplitStream {
    Topology,
    Features,
}

/// Memory-mapped shard reader. Provides zero-copy edge list access by decoding
/// offsets and slicing into the edge data file, plus optional raw file handles
/// for batched `io_uring` / `O_DIRECT` reads.
pub struct ShardReader {
    offsets_mmap: Mmap,
    edges: Mmap,
    features: Option<SplitFeatures>,
    features_io: Option<IoFile>,
    edges_io: Option<IoFile>,
    feature_io_mode: IoMode,
    walk_io_mode: IoMode,
    io_uring_qd: usize,
    header: OffsetFileHeader,
    header_len: usize,
    layouts: Arc<Vec<RelationLayout>>,
    edge_count: u64,
    has_node_data: bool,
}

impl ShardReader {
    pub fn open(
        dir: &Path,
        layouts: Arc<Vec<RelationLayout>>,
        has_node_data: bool,
    ) -> Result<Self> {
        Self::open_with_io_config(dir, layouts, has_node_data, IoConfig::from_env()?)
    }

    pub fn open_with_io_config(
        dir: &Path,
        layouts: Arc<Vec<RelationLayout>>,
        has_node_data: bool,
        io_config: IoConfig,
    ) -> Result<Self> {
        let offsets_path = dir.join(OFFSETS_FILENAME);
        let edges_path = dir.join(EDGES_FILENAME);
        let offsets_file = File::open(&offsets_path)?;
        let edges_file = File::open(&edges_path)?;
        let offsets = unsafe { Mmap::map(&offsets_file)? };
        let edges = unsafe { Mmap::map(&edges_file)? };
        advise_random(&edges);
        let header_len = bincode::serialized_size(&OffsetFileHeader::new(0, 0))
            .map_err(|_| DiskgraphError::InvalidMetadata("invalid offsets header".into()))?
            as usize;
        if offsets.len() < header_len {
            return Err(DiskgraphError::InvalidMetadata("invalid offsets header".into()).into());
        }
        let header: OffsetFileHeader = bincode::deserialize(&offsets[..header_len])
            .map_err(|_| DiskgraphError::InvalidMetadata("invalid offsets header".into()))?;
        let split = match header.version {
            LAYOUT_VERSION => false,
            SPLIT_LAYOUT_VERSION => true,
            version => {
                return Err(DiskgraphError::InvalidMetadata(format!(
                    "unsupported offsets layout version {version}, expected {LAYOUT_VERSION} or {SPLIT_LAYOUT_VERSION}"
                ))
                .into());
            }
        };
        if !matches!(header.delta_bytes, 2..=4) {
            return Err(
                DiskgraphError::InvalidMetadata("offset delta width invalid".into()).into(),
            );
        }
        let (features, features_io) = if split {
            if !has_node_data
                || header.node_data_len_bytes != 0
                || header.delta_chunk as usize != DELTA_CHUNK
                || header.nodes.checked_add(1) != Some(header.total_offsets)
                || header.nodes > offsets.len() as u64
            {
                return Err(
                    DiskgraphError::InvalidMetadata("invalid split offsets header".into()).into(),
                );
            }
            let file = File::open(dir.join(FEATURE_OFFSETS_FILENAME)).with_context(|| {
                format!(
                    "cannot open {FEATURE_OFFSETS_FILENAME} in {}. Rebuild split indexes created with paired offsets",
                    dir.display()
                )
            })?;
            let row_offsets = unsafe { Mmap::map(&file)? };
            if row_offsets.len() != offsets.len() - header_len {
                return Err(
                    DiskgraphError::InvalidMetadata("split offset length mismatch".into()).into(),
                );
            }
            let features_path = dir.join(FEATURES_FILENAME);
            let file = File::open(&features_path)?;
            let data = unsafe { Mmap::map(&file)? };
            advise_random(&data);
            let io_file = IoFile::open(&features_path, io_config.feature_io)?;
            (
                Some(SplitFeatures {
                    offsets: row_offsets,
                    data,
                }),
                io_file,
            )
        } else {
            (None, None)
        };
        if features.is_none() && !matches!(header.node_data_len_bytes, 2..=4) {
            return Err(
                DiskgraphError::InvalidMetadata("node data len width invalid".into()).into(),
            );
        }
        let edges_io = IoFile::open(&edges_path, io_config.walk_io)?;
        let edge_count = header.edge_count;
        tracing::info!(
            dir = %dir.display(),
            edge_count,
            total_offsets = header.total_offsets,
            delta_bytes = header.delta_bytes,
            node_data_len_bytes = header.node_data_len_bytes,
            feature_io = ?io_config.feature_io,
            walk_io = ?io_config.walk_io,
            "Shard reader opened"
        );
        let reader = Self {
            offsets_mmap: offsets,
            features,
            features_io,
            edges_io,
            feature_io_mode: if split {
                io_config.feature_io
            } else {
                IoMode::Mmap
            },
            walk_io_mode: io_config.walk_io,
            io_uring_qd: crate::io_uring_io::clamp_qd(io_config.qd),
            edges,
            header,
            header_len,
            layouts,
            edge_count,
            has_node_data,
        };
        if let Some(features) = &reader.features {
            if reader.split_offset(header.nodes, SplitStream::Topology)? != reader.edges.len()
                || reader.split_offset(header.nodes, SplitStream::Features)? != features.data.len()
            {
                return Err(
                    DiskgraphError::InvalidMetadata("split shard size mismatch".into()).into(),
                );
            }
        }
        Ok(reader)
    }

    #[inline]
    pub fn has_separate_features(&self) -> bool {
        self.features.is_some()
    }

    #[inline]
    pub fn feature_io_mode(&self) -> IoMode {
        self.feature_io_mode
    }

    #[inline]
    pub fn walk_io_mode(&self) -> IoMode {
        self.walk_io_mode
    }

    #[inline]
    pub fn io_uring_qd(&self) -> usize {
        self.io_uring_qd
    }

    #[inline]
    pub fn features_raw_fd(&self) -> Option<RawIoFd> {
        self.features_io.as_ref().map(IoFile::raw_fd)
    }

    #[inline]
    pub fn edges_raw_fd(&self) -> Option<RawIoFd> {
        self.edges_io.as_ref().map(IoFile::raw_fd)
    }

    #[inline]
    pub fn is_features_direct_io(&self) -> bool {
        self.features_io.as_ref().is_some_and(IoFile::is_direct)
    }

    #[inline]
    pub fn is_edges_direct_io(&self) -> bool {
        self.edges_io.as_ref().is_some_and(IoFile::is_direct)
    }

    pub fn header(&self) -> &OffsetFileHeader {
        &self.header
    }

    pub fn edge_count(&self) -> u64 {
        self.edge_count
    }

    pub fn offsets_len(&self) -> u64 {
        self.offsets_mmap.len() as u64
            + self.features.as_ref().map_or(0, |f| f.offsets.len() as u64)
    }

    pub fn edges_len(&self) -> u64 {
        self.edges.len() as u64
    }

    /// Total mapped payload, including node data in either layout.
    pub fn data_len(&self) -> u64 {
        self.edges_len() + self.features.as_ref().map_or(0, |f| f.data.len() as u64)
    }

    fn split_offset(&self, idx: u64, stream: SplitStream) -> Result<usize> {
        let (offsets, start) = match stream {
            SplitStream::Topology => (&self.offsets_mmap, self.header_len),
            SplitStream::Features => (&self.features.as_ref().expect("split shard").offsets, 0),
        };
        Ok(decode_offset(offsets, self.header.delta_bytes, start, idx)? as usize)
    }

    fn split_offset_pair(&self, idx: u64, stream: SplitStream) -> Result<(usize, usize)> {
        let (offsets, start) = match stream {
            SplitStream::Topology => (&self.offsets_mmap, self.header_len),
            SplitStream::Features => (&self.features.as_ref().expect("split shard").offsets, 0),
        };
        let (lo, hi) = decode_offset_pair(offsets, self.header.delta_bytes, start, idx)?;
        Ok((lo as usize, hi as usize))
    }

    fn split_slice<'a>(
        &self,
        node_idx: u64,
        stream: SplitStream,
        data: &'a [u8],
    ) -> Result<&'a [u8]> {
        let (start, end) = self.split_offset_pair(node_idx, stream)?;
        data.get(start..end).ok_or_else(|| {
            DiskgraphError::InvalidMetadata("split offset outside blob".into()).into()
        })
    }

    fn check_node(&self, node_idx: u64) -> Result<()> {
        if node_idx >= self.header.total_offsets.saturating_sub(1) {
            return Err(DiskgraphError::InvalidMetadata("node index out of range".into()).into());
        }
        Ok(())
    }

    /// Resolve `(offset, len)` in `features.bin` using ONLY RAM-resident `feature_offsets.bin`
    /// without touching `features.bin`. Returns `Ok(None)` on non-split (`v4`) shards.
    pub fn feature_span(&self, local_id: u64) -> Result<Option<(u64, usize)>> {
        self.check_node(local_id)?;
        let Some(features) = &self.features else {
            return Ok(None);
        };
        let (start, end) = self.split_offset_pair(local_id, SplitStream::Features)?;
        if end > features.data.len() || start > end {
            return Err(
                DiskgraphError::InvalidMetadata("split offset outside blob".into()).into(),
            );
        }
        Ok(Some((start as u64, end - start)))
    }

    /// Resolve `(offset, len)` in `edges.bin` using ONLY RAM-resident `offsets.bin`
    /// without touching `edges.bin` or `features.bin`.
    pub fn topology_span(&self, local_id: u64) -> Result<Option<(u64, usize)>> {
        self.check_node(local_id)?;
        let (start, end) = decode_offset_pair(
            &self.offsets_mmap,
            self.header.delta_bytes,
            self.header_len,
            local_id,
        )?;
        let start_byte = start as usize;
        let end_byte = end as usize;
        if end_byte > self.edges.len() || start_byte > end_byte {
            return Err(
                DiskgraphError::InvalidMetadata("offset points outside edge blob".into()).into(),
            );
        }
        Ok(Some((start, end_byte - start_byte)))
    }

    /// Parse a single relation's packed edges from a pre-read `edges.bin` record slice
    /// without touching the memory-mapped `edges.bin` region.
    pub fn relation_segment_from_raw<'a>(
        &'a self,
        raw: &'a [u8],
        relation_id: u16,
    ) -> Result<Option<RelationSegment<'a>>> {
        let inline_features = self.features.is_none() && self.has_node_data;
        let view = EdgeListView {
            raw,
            split_data: None,
            layouts: self.layouts.as_slice(),
            has_node_data: inline_features,
            node_data_len_bytes: if inline_features {
                self.header.node_data_len_bytes
            } else {
                0
            },
        };
        Ok(view.relation_segment(relation_id)?)
    }

    /// Borrow the packed row without decoding topology offsets on split shards.
    pub fn features_for_node(&self, node_idx: u64) -> Result<Option<&[u8]>> {
        if let Some(features) = &self.features {
            self.check_node(node_idx)?;
            return self
                .split_slice(node_idx, SplitStream::Features, &features.data)
                .map(Some);
        }
        Ok(self.edges_for_node(node_idx)?.node_data()?)
    }

    /// Traverse relations without decoding feature offsets on split shards.
    pub fn topology_for_node(&self, node_idx: u64) -> Result<Vec<RelationSegment<'_>>> {
        Ok(self.edge_view(node_idx, false)?.relation_segments()?)
    }

    /// Borrow one relation's packed edges without decoding feature offsets or allocating siblings.
    pub fn relation_segment_for_node(
        &self,
        node_idx: u64,
        relation_id: u16,
    ) -> Result<Option<RelationSegment<'_>>> {
        Ok(self.edge_view(node_idx, false)?.relation_segment(relation_id)?)
    }

    /// Look up the complete record for callers that consume both parts.
    pub fn edges_for_node(&self, node_idx: u64) -> Result<EdgeListView<'_>> {
        self.edge_view(node_idx, true)
    }

    fn edge_view(&self, node_idx: u64, include_features: bool) -> Result<EdgeListView<'_>> {
        self.check_node(node_idx)?;
        if let Some(features) = &self.features {
            let raw = self.split_slice(node_idx, SplitStream::Topology, &self.edges)?;
            let split_data = if include_features {
                Some(self.split_slice(node_idx, SplitStream::Features, &features.data)?)
            } else {
                None
            };
            return Ok(EdgeListView {
                raw,
                split_data,
                layouts: &self.layouts,
                has_node_data: include_features,
                node_data_len_bytes: 0,
            });
        }
        let (start, end) = decode_offset_pair(
            &self.offsets_mmap,
            self.header.delta_bytes,
            self.header_len,
            node_idx,
        )?;
        let start_byte = start as usize;
        let end_byte = end as usize;
        if end_byte > self.edges.len() || start_byte > end_byte {
            return Err(
                DiskgraphError::InvalidMetadata("offset points outside edge blob".into()).into(),
            );
        }
        let raw = &self.edges[start_byte..end_byte];
        Ok(EdgeListView {
            raw,
            split_data: None,
            layouts: self.layouts.as_slice(),
            has_node_data: self.has_node_data,
            node_data_len_bytes: self.header.node_data_len_bytes,
        })
    }

    /// Touch every 4 KiB page of `offsets.bin` (and `feature_offsets.bin` when split)
    /// so offset tables are resident in RAM without touching `edges.bin` or `features.bin`.
    pub fn warm_offsets_in_ram(&self) -> u8 {
        let mut acc = 0u8;
        for byte in self.offsets_mmap.iter().step_by(4096) {
            acc ^= *byte;
        }
        if let Some(last) = self.offsets_mmap.last() {
            acc ^= *last;
        }
        if let Some(features) = &self.features {
            for byte in features.offsets.iter().step_by(4096) {
                acc ^= *byte;
            }
            if let Some(last) = features.offsets.last() {
                acc ^= *last;
            }
        }
        acc
    }

    /// Drop process PTEs on mapped `edges.bin` and `features.bin` via `MADV_DONTNEED`
    /// so a subsequent `POSIX_FADV_DONTNEED` can evict clean pages from the OS page cache.
    pub fn evict_payload_mmaps(&self) {
        advise_dontneed(&self.edges);
        if let Some(features) = &self.features {
            advise_dontneed(&features.data);
        }
    }
}

#[cfg(unix)]
fn advise_dontneed(map: &Mmap) {
    if !map.is_empty() {
        let _ = unsafe {
            madvise(
                map.as_ptr() as *mut libc::c_void,
                map.len(),
                libc::MADV_DONTNEED,
            )
        };
    }
}

#[cfg(windows)]
fn advise_dontneed(_map: &Mmap) {}

#[cfg(unix)]
fn advise_random(map: &Mmap) {
    let ret = unsafe {
        madvise(
            map.as_ptr() as *mut libc::c_void,
            map.len(),
            libc::MADV_RANDOM,
        )
    };
    if ret != 0 {
        let _ = std::io::Error::last_os_error();
    }
}

#[cfg(windows)]
fn advise_random(_map: &Mmap) {}

pub(crate) fn decode_offset(
    offsets: &[u8],
    delta_bytes: u8,
    header_len: usize,
    idx: u64,
) -> Result<u64> {
    let (mut cursor, within) = locate_chunk(offsets, delta_bytes, header_len, idx)?;
    cursor += 2;
    let base_bytes: [u8; 8] = offsets[cursor..cursor + 8]
        .try_into()
        .map_err(|_| DiskgraphError::InvalidMetadata("offset base slice error".into()))?;
    let base = u64::from_le_bytes(base_bytes);
    if within == 0 {
        return Ok(base);
    }
    cursor += 8;
    let mut acc = base;
    match delta_bytes {
        2 => {
            for _ in 0..within {
                if cursor + 2 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]);
                acc = acc.checked_add(delta as u64).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 2;
            }
        }
        3 => {
            let mut remaining = within;
            while remaining >= 4 {
                if cursor + 12 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                for _ in 0..4 {
                    let delta = offsets[cursor] as u64
                        | ((offsets[cursor + 1] as u64) << 8)
                        | ((offsets[cursor + 2] as u64) << 16);
                    acc = acc.checked_add(delta).ok_or_else(|| {
                        DiskgraphError::InvalidMetadata("offset delta overflow".into())
                    })?;
                    cursor += 3;
                }
                remaining -= 4;
            }
            for _ in 0..remaining {
                if cursor + 3 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = offsets[cursor] as u64
                    | ((offsets[cursor + 1] as u64) << 8)
                    | ((offsets[cursor + 2] as u64) << 16);
                acc = acc.checked_add(delta).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 3;
            }
        }
        4 => {
            for _ in 0..within {
                if cursor + 4 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = u32::from_le_bytes([
                    offsets[cursor],
                    offsets[cursor + 1],
                    offsets[cursor + 2],
                    offsets[cursor + 3],
                ]);
                acc = acc.checked_add(delta as u64).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 4;
            }
        }
        _ => {
            return Err(
                DiskgraphError::InvalidMetadata("offset delta width invalid".into()).into(),
            );
        }
    }
    Ok(acc)
}

fn chunk_bytes(count: usize, width: u8) -> usize {
    10 + (count - 1) * width as usize
}

/// Decode consecutive offsets `(offset[idx], offset[idx + 1])` in a single chunk walk
/// whenever both indices fall within the same delta chunk (63 out of 64 lookups).
pub(crate) fn decode_offset_pair(
    offsets: &[u8],
    delta_bytes: u8,
    header_len: usize,
    idx: u64,
) -> Result<(u64, u64)> {
    let (chunk_start, within) = locate_chunk(offsets, delta_bytes, header_len, idx)?;
    let count = u16::from_le_bytes([offsets[chunk_start], offsets[chunk_start + 1]]) as u64;
    let base_bytes: [u8; 8] = offsets[chunk_start + 2..chunk_start + 10]
        .try_into()
        .map_err(|_| DiskgraphError::InvalidMetadata("offset base slice error".into()))?;
    let mut acc = u64::from_le_bytes(base_bytes);
    let mut cursor = chunk_start + 10;
    let width = delta_bytes as usize;
    if !matches!(delta_bytes, 2..=4) {
        return Err(DiskgraphError::InvalidMetadata("offset delta width invalid".into()).into());
    }
    let needed = cursor
        .checked_add((within as usize).saturating_mul(width))
        .ok_or_else(|| DiskgraphError::InvalidMetadata("offset delta out of bounds".into()))?;
    if needed > offsets.len() {
        return Err(DiskgraphError::InvalidMetadata("offset delta out of bounds".into()).into());
    }
    match delta_bytes {
        2 => {
            for _ in 0..within {
                let delta = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]) as u64;
                acc = acc.checked_add(delta).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 2;
            }
        }
        3 => {
            for _ in 0..within {
                let delta = offsets[cursor] as u64
                    | ((offsets[cursor + 1] as u64) << 8)
                    | ((offsets[cursor + 2] as u64) << 16);
                acc = acc.checked_add(delta).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 3;
            }
        }
        4 => {
            for _ in 0..within {
                let delta = u32::from_le_bytes([
                    offsets[cursor],
                    offsets[cursor + 1],
                    offsets[cursor + 2],
                    offsets[cursor + 3],
                ]) as u64;
                acc = acc.checked_add(delta).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 4;
            }
        }
        _ => unreachable!(),
    }
    let start = acc;
    let end = if within + 1 < count {
        if cursor + width > offsets.len() {
            return Err(
                DiskgraphError::InvalidMetadata("offset delta out of bounds".into()).into(),
            );
        }
        let next_delta = match delta_bytes {
            2 => u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]) as u64,
            3 => {
                offsets[cursor] as u64
                    | ((offsets[cursor + 1] as u64) << 8)
                    | ((offsets[cursor + 2] as u64) << 16)
            }
            4 => u32::from_le_bytes([
                offsets[cursor],
                offsets[cursor + 1],
                offsets[cursor + 2],
                offsets[cursor + 3],
            ]) as u64,
            _ => unreachable!(),
        };
        start
            .checked_add(next_delta)
            .ok_or_else(|| DiskgraphError::InvalidMetadata("offset delta overflow".into()))?
    } else {
        decode_offset(offsets, delta_bytes, header_len, idx + 1)?
    };
    Ok((start, end))
}

/// Chunks are fixed-size (`DELTA_CHUNK` offsets, last one partial), so a
/// chunk's byte position follows from its index without a directory.
fn locate_chunk(
    offsets: &[u8],
    delta_bytes: u8,
    header_len: usize,
    idx: u64,
) -> Result<(usize, u64)> {
    let chunk = DELTA_CHUNK as u64;
    let chunk_idx = idx / chunk;
    let stride = chunk_bytes(DELTA_CHUNK, delta_bytes) as u64;
    let cursor = header_len as u64 + chunk_idx * stride;
    if cursor + 10 > offsets.len() as u64 {
        return Err(DiskgraphError::InvalidMetadata("offset chunk missing".into()).into());
    }
    let cursor = cursor as usize;
    let count = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]) as u64;
    let within = idx % chunk;
    if within >= count {
        return Err(DiskgraphError::InvalidMetadata("offset chunk range mismatch".into()).into());
    }
    Ok((cursor, within))
}
